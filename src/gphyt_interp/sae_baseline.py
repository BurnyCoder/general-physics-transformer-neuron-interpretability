"""
BatchTopK Sparse Autoencoder (SAE) baseline, Goodfire near-copy audit, and Sparse Linear Probes.

Global context:
    Implements the two primary non-native mechanistic interpretability baselines
    from the literature:
      1. BatchTopK SAE (Bussmann, Leask & Nanda, 2024, arXiv:2412.06410) trained
         on GPhyT MLP activations across early/mid/late depths with resumable
         checkpoints and live metrics dashboard streaming. Evaluates Goodfire's
         exact SAE near-copy test (`max_n |cos(d_i, e_n)| > 0.8`) and unique-
         direction ablation test (`already-clean.goodfire.com`).
      2. L1-regularized Sparse Linear Probes (Lasso) matching Rosenfeld &
         Sonnewald (2026, arXiv:2606.11657) on continuum dynamics observables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import temporary_hooks
from gphyt_interp.logging_utils import LiveMetricsWriter
from gphyt_interp.observables import OBSERVABLE_NAMES, compute_physics_losses


class BatchTopKSAE(nn.Module):
    """BatchTopK Sparse Autoencoder with unit-norm decoder columns and pre-encoder centering.

    Local explanation:
        Follows Bussmann et al. (2024, arXiv:2412.06410): subtracts learned
        decoder bias `b_dec` before encoding, retains the largest `B * k`
        positive pre-activations across the batch (fixing average L0 = k while
        allowing per-token L0 flexibility), and reconstructs via unit-norm
        decoder dictionary columns `W_dec`.
    """

    def __init__(self, d_in: int, d_sae: int, k: int = 32) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.k = int(k)

        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_sae, bias=True)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        # Initialize decoder as transpose of encoder and normalize columns to unit L2 norm.
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)
            self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project every decoder dictionary atom `W_dec[:, i]` onto the unit sphere."""
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def encode(self, x: torch.Tensor, use_batch_topk: bool = True) -> torch.Tensor:
        """Encode `(B, d_in)` activations into sparse `(B, d_sae)` latent codes."""
        pre = F.relu(self.encoder(x - self.b_dec))
        b = pre.shape[0]
        if use_batch_topk:
            total_k = min(b * self.k, pre.numel())
            flat = pre.reshape(-1)
            vals, idx = torch.topk(flat, k=total_k, dim=0)
            out = torch.zeros_like(flat)
            out.scatter_(0, idx, vals)
            return out.reshape(b, self.d_sae)
        # Per-token Top-K mode for single-sample deterministic inference.
        k_tok = min(self.k, self.d_sae)
        vals, idx = torch.topk(pre, k=k_tok, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct `(B, d_in)` activations from sparse latent codes `z`."""
        return self.decoder(z) + self.b_dec

    def forward(self, x: torch.Tensor, use_batch_topk: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, use_batch_topk=use_batch_topk)
        x_hat = self.decode(z)
        return x_hat, z


def train_batchtopk_sae(
    train_acts: torch.Tensor,
    val_acts: torch.Tensor,
    expansion_factor: int = 4,
    k: int = 32,
    steps: int = 600,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
    metrics_writer: Optional[LiveMetricsWriter] = None,
    phase_label: str = "sae_train",
) -> Tuple[BatchTopKSAE, Dict[str, Any]]:
    """Train a BatchTopK SAE with checkpoint resume support and live dashboard metrics."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    d_in = train_acts.shape[-1]
    d_sae = d_in * expansion_factor
    sae = BatchTopKSAE(d_in=d_in, d_sae=d_sae, k=k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    start_step = 0
    history: List[Dict[str, float]] = []
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        sae.load_state_dict({k_n: v.float() for k_n, v in state["sae_state_dict"].items()})
        if "opt_state_dict" in state:
            opt.load_state_dict(state["opt_state_dict"])
        start_step = int(state.get("step", 0))
        history = list(state.get("history", []))

    x_tr = train_acts.float().to(dev)
    x_va = val_acts.float().to(dev)
    n_tr = x_tr.shape[0]
    bs = min(batch_size, n_tr)
    # Initialize decoder bias to Discovery mean for fast stable convergence.
    if start_step == 0:
        with torch.no_grad():
            sae.b_dec.copy_(x_tr.mean(dim=0))

    active_tracker = torch.zeros(d_sae, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)

    for step in range(start_step + 1, steps + 1):
        idx = torch.randint(0, n_tr, (bs,), generator=gen).to(dev)
        xb = x_tr[idx]

        opt.zero_grad()
        x_hat, z = sae(xb, use_batch_topk=True)
        mse_loss = F.mse_loss(x_hat, xb)
        # Auxiliary dead-latent revival loss (Gao et al., 2024; Bussmann et al., 2024).
        active_now = (z > 0).float().sum(dim=0)
        active_tracker = 0.99 * active_tracker + 0.01 * (active_now > 0).float()
        dead_mask = active_tracker < 1e-4
        aux_loss = torch.tensor(0.0, device=dev)
        if dead_mask.any():
            residual = (xb - x_hat).detach()
            pre_dead = F.relu(sae.encoder(xb - sae.b_dec)) * dead_mask.float().unsqueeze(0)
            k_aux = min(max(k, 16), int(dead_mask.sum().item()))
            vals, d_idx = torch.topk(pre_dead, k=k_aux, dim=-1)
            z_aux = torch.zeros_like(pre_dead).scatter_(-1, d_idx, vals)
            aux_recon = sae.decoder(z_aux)
            aux_loss = (1.0 / 32.0) * F.mse_loss(aux_recon, residual)

        loss = mse_loss + aux_loss
        loss.backward()
        opt.step()
        sae.normalize_decoder_()

        if step == 1 or step % 25 == 0 or step == steps:
            with torch.no_grad():
                # Chunk validation eval to keep peak VRAM safely under 6 GB for XL (d_sae=20,480).
                va_mse_sum = 0.0
                va_l0_sum = 0.0
                va_fired = torch.zeros(d_sae, device=dev, dtype=torch.bool)
                n_va = x_va.shape[0]
                for vi in range(0, n_va, 1024):
                    xv = x_va[vi : vi + 1024]
                    vh, vz = sae(xv, use_batch_topk=False)
                    va_mse_sum += float(F.mse_loss(vh, xv, reduction="sum").item())
                    va_l0_sum += float((vz > 0).float().sum().item())
                    va_fired |= (vz > 0).any(dim=0)
                va_mse = va_mse_sum / max(n_va * d_in, 1)
                va_var = float(x_va.var(unbiased=False).item()) + 1e-12
                fvu = va_mse / va_var
                l0 = va_l0_sum / max(n_va, 1)
                dead_frac = float((~va_fired).float().mean().item())
            rec = {
                "step": int(step),
                "train_mse": float(mse_loss.item()),
                "val_mse": va_mse,
                "val_fvu": float(fvu),
                "val_l0": l0,
                "dead_latent_frac": dead_frac,
            }
            history.append(rec)
            if metrics_writer is not None:
                metrics_writer.emit(phase_label, step, rec)
            if checkpoint_path is not None and (step % 250 == 0 or step == steps):
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                # Save compact float16 weights-only at final step for clean HF upload; include opt state mid-run.
                payload = {
                    "sae_state_dict": {k_n: v.detach().to(torch.float16 if step == steps else torch.float32).cpu() for k_n, v in sae.state_dict().items()},
                    "step": step,
                    "d_in": d_in,
                    "d_sae": d_sae,
                    "k": k,
                    "seed": seed,
                    "history": history,
                }
                if step < steps:
                    payload["opt_state_dict"] = opt.state_dict()
                torch.save(payload, checkpoint_path)

    sae.eval()
    return sae, {
        "d_in": d_in,
        "d_sae": d_sae,
        "k": k,
        "expansion_factor": expansion_factor,
        "seed": seed,
        "final": history[-1] if history else {},
        "history": history,
    }


@torch.inference_mode()
def evaluate_sae_goodfire_audit(
    model: nn.Module,
    sae: BatchTopKSAE,
    layer: int,
    test_windows: Sequence[TrajectoryWindow],
    device: torch.device,
    dtype: torch.dtype,
    near_copy_thresh: float = 0.80,
    unique_thresh: float = 0.70,
) -> Dict[str, Any]:
    """Run Goodfire's SAE near-copy alignment & unique-direction ablation test on held-out physics.

    Global context:
        Directly tests Cammarata's finding (`already-clean.goodfire.com`, §What
        Dictionaries Learn):
          1. What fraction of active SAE atoms are near-copies of a single native
             neuron (`max_n |W_dec[n, i]| > 0.80`, since columns are unit-norm)?
          2. When replacing MLP activations with the SAE reconstruction, how much
             does held-out physics NMSE change when we ablate ALL SAE atoms that
             do NOT match a single native neuron (`max_n |W_dec[n, i]| < 0.70`)
             versus ablating neuron-aligned atoms?
    """
    sae = sae.to(device).eval()
    w_dec = sae.decoder.weight.detach().float()  # (d_mlp, d_sae), unit-norm columns!
    # Cosine similarity of SAE atom i with standard basis vector e_n is simply |W_dec[n, i]|!
    max_cos_per_atom, best_neuron_per_atom = w_dec.abs().max(dim=0)  # (d_sae,)
    max_cos_np = max_cos_per_atom.cpu().numpy()

    # Track which SAE atoms actually fire on held-out test physics.
    fire_counts = torch.zeros(sae.d_sae, device=device)
    activity_mass = torch.zeros(sae.d_sae, device=device)

    intact_nmse, full_sae_nmse, keep_aligned_nmse, keep_unique_nmse = [], [], [], []
    aligned_mask = max_cos_per_atom >= unique_thresh
    unique_mask = ~aligned_mask

    for w in test_windows:
        x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
        tgt = w.y[:1].unsqueeze(0).to(device=device)

        # 1. Intact
        y0 = model(x)
        intact_nmse.append(float(compute_physics_losses(y0, tgt, active_channels=w.active_channels)["nmse"].item()))

        # 2. Full SAE replacement (and tally firing mass)
        def _sae_replace(mode: str):
            def _fn(a: torch.Tensor) -> torch.Tensor:
                orig_shape = a.shape
                flat = a.reshape(-1, sae.d_in).float()
                z = sae.encode(flat, use_batch_topk=False)
                if mode == "full":
                    fire_counts.add_((z > 0).float().sum(dim=0))
                    activity_mass.add_(z.sum(dim=0))
                elif mode == "keep_aligned":
                    z = z * aligned_mask.float().unsqueeze(0)
                elif mode == "keep_unique":
                    z = z * unique_mask.float().unsqueeze(0)
                recon = sae.decode(z).to(dtype=a.dtype).reshape(orig_shape)
                return recon

            return _fn

        for mode, bucket in (
            ("full", full_sae_nmse),
            ("keep_aligned", keep_aligned_nmse),
            ("keep_unique", keep_unique_nmse),
        ):
            with temporary_hooks(model) as hm:
                hm.attach_post_gelu_hook(layer, _sae_replace(mode))
                ym = model(x)
            bucket.append(float(compute_physics_losses(ym, tgt, active_channels=w.active_channels)["nmse"].item()))

    active_atoms = (fire_counts > 0).cpu().numpy()
    mass_np = activity_mass.cpu().numpy()
    total_mass = float(mass_np.sum()) + 1e-12

    active_cos = max_cos_np[active_atoms] if active_atoms.any() else max_cos_np
    near_copy_atom_frac = float((active_cos >= near_copy_thresh).mean())
    near_copy_mass_frac = float(mass_np[max_cos_np >= near_copy_thresh].sum() / total_mass)
    aligned_mass_frac = float(mass_np[max_cos_np >= unique_thresh].sum() / total_mass)

    intact_m = max(float(np.mean(intact_nmse)), 1e-12)
    return {
        "layer": int(layer),
        "n_active_atoms": int(active_atoms.sum()),
        "n_total_atoms": int(sae.d_sae),
        "mean_max_cos_active": float(active_cos.mean()),
        "median_max_cos_active": float(np.median(active_cos)),
        "near_copy_atom_frac_gt_08": near_copy_atom_frac,
        "near_copy_activity_mass_frac_gt_08": near_copy_mass_frac,
        "aligned_activity_mass_frac_gt_07": aligned_mass_frac,
        "intact_nmse": intact_m,
        "full_sae_nmse": float(np.mean(full_sae_nmse)),
        "full_sae_ratio": float(np.mean(full_sae_nmse) / intact_m),
        "ablate_unique_keep_aligned_nmse": float(np.mean(keep_aligned_nmse)),
        "ablate_unique_keep_aligned_ratio": float(np.mean(keep_aligned_nmse) / intact_m),
        "ablate_aligned_keep_unique_nmse": float(np.mean(keep_unique_nmse)),
        "ablate_aligned_keep_unique_ratio": float(np.mean(keep_unique_nmse) / intact_m),
        "max_cos_histogram": np.histogram(active_cos, bins=np.linspace(0.0, 1.0, 21))[0].tolist(),
        "best_neuron_indices": best_neuron_per_atom.cpu().numpy().tolist()[:256],
    }


def run_sparse_linear_probes(
    disc_acts: np.ndarray,
    disc_obs: np.ndarray,
    test_acts: np.ndarray,
    test_obs: np.ndarray,
    alpha: float = 0.05,
    observable_subset: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fit L1-regularized Lasso linear probes on Discovery activations -> Held-Out Test R^2.

    Global context:
        Provides a direct representation-level baseline following Rosenfeld &
        Sonnewald (2026, arXiv:2606.11657) so we can distinguish between
        "observable is decodable linearly across many neurons" vs. "observable
        is localized in a single native neuron".
    """
    names = list(
        observable_subset
        or (
            "pressure",
            "density",
            "vel_x",
            "vel_y",
            "speed",
            "kinetic_energy",
            "vorticity",
            "enstrophy",
            "divergence",
            "grad_pressure",
            "buoyancy_flux",
            "temporal_rate",
        )
    )
    name_to_idx = {n: i for i, n in enumerate(OBSERVABLE_NAMES)}

    # Standardize inputs using Discovery statistics strictly.
    mu_x = disc_acts.mean(axis=0, keepdims=True)
    sd_x = disc_acts.std(axis=0, keepdims=True) + 1e-6
    x_tr = (disc_acts - mu_x) / sd_x
    x_te = (test_acts - mu_x) / sd_x

    results: Dict[str, Any] = {}
    for name in names:
        oi = name_to_idx[name]
        y_tr = disc_obs[:, oi]
        y_te = test_obs[:, oi]
        y_mu, y_sd = float(y_tr.mean()), float(y_tr.std()) + 1e-8
        y_tr_z = (y_tr - y_mu) / y_sd
        y_te_z = (y_te - y_mu) / y_sd

        # Best single native neuron R^2 on held-out test (selected on Discovery).
        corrs = np.abs((x_tr.T @ y_tr_z) / max(len(y_tr_z), 1))
        best_n = int(np.argmax(corrs))
        slope = float(np.dot(x_tr[:, best_n], y_tr_z) / (np.dot(x_tr[:, best_n], x_tr[:, best_n]) + 1e-8))
        single_pred = slope * x_te[:, best_n]
        single_r2 = float(r2_score(y_te_z, single_pred))

        # Sparse Lasso probe across the layer.
        lasso = Lasso(alpha=alpha, max_iter=1500, random_state=42)
        lasso.fit(x_tr, y_tr_z)
        probe_pred = lasso.predict(x_te)
        probe_r2 = float(r2_score(y_te_z, probe_pred))
        nnz = int(np.sum(np.abs(lasso.coef_) > 1e-4))
        results[name] = {
            "best_single_neuron": best_n,
            "single_neuron_r2": single_r2,
            "sparse_probe_r2": probe_r2,
            "probe_nonzero_neurons": nnz,
        }
    return results


@torch.inference_mode()
def evaluate_sae_vs_native_head_to_head(
    model: nn.Module,
    sae: BatchTopKSAE,
    layer: int,
    disc_acts: torch.Tensor,
    disc_obs: np.ndarray,
    test_windows: Sequence[TrajectoryWindow],
    device: torch.device,
    dtype: torch.dtype,
    target_observables: Sequence[str] = ("vel_x", "vel_y", "vorticity", "kinetic_energy", "temporal_rate"),
    operating_alpha: float = 2.0,
) -> Dict[str, Any]:
    """Head-to-head H4 comparison: BatchTopK SAE atoms vs. Native Neurons on selectivity & causal steering.

    Local explanation:
        1. Computes peak physical observable correlation `|r|` on Discovery tokens
           for every native neuron and every active SAE latent.
        2. For each physical target observable, picks the best Discovery native
           neuron `n*` and best Discovery SAE latent `s*`, matches their EXACT
           residual-stream write norm `||Delta h||_2` via `W_down`, steers both
           on held-out test windows, and compares target shift & specificity ratio.
    """
    from gphyt_interp.hooks import get_mlp_modules
    from gphyt_interp.observables import STEERING_TARGET_OBSERVABLES, compute_global_observable_scalars

    sae = sae.to(device).eval()
    _, _, _, down_lin = get_mlp_modules(model, layer)
    w_down = down_lin.weight.detach().float().cpu()  # (d_model, d_mlp)

    # Encode Discovery tokens in chunks to get SAE latents (N, d_sae).
    n_tok = min(4096, disc_acts.shape[0])
    x_d = disc_acts[:n_tok].float()
    z_chunks = []
    for i in range(0, n_tok, 1024):
        z_chunks.append(sae.encode(x_d[i : i + 1024].to(device), use_batch_topk=False).cpu())
    z_d = torch.cat(z_chunks, dim=0).numpy()  # (n_tok, d_sae)
    a_d = x_d.numpy()  # (n_tok, d_mlp)
    obs_d = disc_obs[:n_tok]  # (n_tok, 25)

    obs_z = (obs_d - obs_d.mean(axis=0, keepdims=True)) / (obs_d.std(axis=0, keepdims=True) + 1e-8)

    def _max_abs_corr(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = mat.mean(axis=0, keepdims=True)
        sd = mat.std(axis=0, keepdims=True)
        active = sd[0] > 1e-7
        corr_mat = np.zeros((mat.shape[1], obs_z.shape[1]), dtype=np.float32)
        if active.any():
            mz = (mat[:, active] - mu[:, active]) / sd[:, active]
            corr_mat[active] = np.abs((mz.T @ obs_z) / float(n_tok))
        return corr_mat, active

    nat_corrs, nat_active = _max_abs_corr(a_d)
    sae_corrs, sae_active = _max_abs_corr(z_d)

    nat_peak = nat_corrs[nat_active].max(axis=1)
    sae_peak = sae_corrs[sae_active].max(axis=1) if sae_active.any() else np.zeros(1)

    # Baseline held-out observables for exact matched steering test.
    base_obs = []
    for w in test_windows:
        x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
        y0 = model(x)
        sc = compute_global_observable_scalars(y0, last_input_frame=x[:, -1:])
        base_obs.append({k: float(v.item()) for k, v in sc.items()})

    name_to_idx = {n: i for i, n in enumerate(OBSERVABLE_NAMES)}
    w_dec = sae.decoder.weight.detach().float().cpu()  # (d_mlp, d_sae)
    steering_pairs: Dict[str, Any] = {}

    for obs_name in target_observables:
        oi = name_to_idx[obs_name]
        best_n = int(np.argmax(nat_corrs[:, oi]))
        best_s = int(np.argmax(sae_corrs[:, oi]))
        n_std = float(a_d[:, best_n].std()) + 1e-6
        target_res_norm = operating_alpha * n_std * (float(w_down[:, best_n].norm().item()) + 1e-12)

        # Native steering shift & specificity.
        base_scale = abs(float(np.mean([b[obs_name] for b in base_obs]))) + 1e-3

        def _eval_vec(vec_mlp: torch.Tensor, scale: float) -> Tuple[float, float]:
            sh, co = [], []
            with temporary_hooks(model) as hm:
                hm.intervene_add_direction(layer, vec_mlp, scale=scale)
                for wi, w in enumerate(test_windows):
                    x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
                    ys = model(x)
                    sc = compute_global_observable_scalars(ys, last_input_frame=x[:, -1:])
                    sh.append(float(sc[obs_name].item()) - base_obs[wi][obs_name])
                    others = [
                        abs(float(sc[k].item()) - base_obs[wi][k]) / (abs(base_obs[wi][k]) + 1e-3)
                        for k in STEERING_TARGET_OBSERVABLES
                        if k != obs_name
                    ]
                    co.append(float(np.mean(others)))
            m_sh = float(np.mean(sh))
            spec = (abs(m_sh) / base_scale) / (float(np.mean(co)) + 1e-6)
            return m_sh, spec

        e_n = torch.zeros(a_d.shape[1], dtype=torch.float32)
        e_n[best_n] = 1.0
        nat_shift, nat_spec = _eval_vec(e_n, scale=operating_alpha * n_std)

        s_dir = w_dec[:, best_s]
        s_res_norm = float(torch.matmul(w_down, s_dir).norm().item()) + 1e-12
        sae_shift, sae_spec = _eval_vec(s_dir, scale=target_res_norm / s_res_norm)

        steering_pairs[obs_name] = {
            "best_native_neuron": best_n,
            "best_native_corr": float(nat_corrs[best_n, oi]),
            "native_shift": nat_shift,
            "native_specificity": nat_spec,
            "best_sae_atom": best_s,
            "best_sae_corr": float(sae_corrs[best_s, oi]),
            "best_sae_max_neuron_cos": float(s_dir.abs().max().item()),
            "sae_shift": sae_shift,
            "sae_specificity": sae_spec,
        }

    return {
        "layer": int(layer),
        "native_selectivity_mean": float(nat_peak.mean()),
        "native_selectivity_p90": float(np.quantile(nat_peak, 0.90)),
        "sae_selectivity_mean": float(sae_peak.mean()),
        "sae_selectivity_p90": float(np.quantile(sae_peak, 0.90)),
        "steering_head_to_head": steering_pairs,
    }
