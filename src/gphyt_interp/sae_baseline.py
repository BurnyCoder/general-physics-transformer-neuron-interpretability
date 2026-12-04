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
        sae.load_state_dict(state["sae_state_dict"])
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
                va_hat, va_z = sae(x_va, use_batch_topk=False)
                va_mse = float(F.mse_loss(va_hat, x_va).item())
                va_var = float(x_va.var(unbiased=False).item()) + 1e-12
                fvu = va_mse / va_var
                l0 = float((va_z > 0).float().sum(dim=-1).mean().item())
                dead_frac = float(((va_z > 0).sum(dim=0) == 0).float().mean().item())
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
            if checkpoint_path is not None and (step % 200 == 0 or step == steps):
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "sae_state_dict": sae.state_dict(),
                        "opt_state_dict": opt.state_dict(),
                        "step": step,
                        "history": history,
                    },
                    checkpoint_path,
                )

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
    names = list(observable_subset or OBSERVABLE_NAMES[:12])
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
