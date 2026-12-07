"""
Pillar 3: Gradient-attribution screening, causal single-neuron steering, and counterfactual patching.

Global context:
    Implements the core discovery and causal validation workflow for finding
    steerable native physics neurons in GPhyT:
      1. High-throughput first-order gradient screening across ALL MLP layers
         and neurons (up to 163,840 neurons in `gphyt-XL`) for 11 physical
         observables, keeping model parameter gradients disabled so backward
         passes fit easily inside 8 GB VRAM.
      2. Validation-split candidate shortlisting (zero test cherry-picking).
      3. Full causal validation on Held-Out Test trajectories & zero-shot OOD
         physics:
           - Monotonic dose-response over alpha in {-3, ..., +3} sigma (preregistered grid)
           - Norm-matched random-neuron & random-direction controls (M=30 default, M=100 for the
             post-hoc high-power subset; the 2026-12-06 confirmatory replication in `h6_replication.py`
             enumerates all 5,119 other neurons of the layer and 7,500 random directions)
           - Target-to-collateral specificity ratio & 10-step rollout stability
           - Spatially-localized 2x2 patch steering & downstream propagation
           - Necessity ablation & counterfactual activation patching
"""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.observables import (
    STEERING_TARGET_OBSERVABLES,
    compute_global_observable_scalars,
    compute_pixel_observables,
)
from gphyt_interp.stats import (
    aggregate_by_trajectory,
    paired_bootstrap_ci,
    permutation_test_against_controls,
)


def screen_steering_candidates_gradient(
    model: nn.Module,
    discovery_windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    target_observables: Sequence[str] = STEERING_TARGET_OBSERVABLES,
    top_k_per_observable: int = 8,
) -> Dict[str, Any]:
    """Screen all MLP neurons via first-order causal sensitivity `d Phi_m / d a_{L,n} * sigma_{L,n}`.

    Local explanation:
        Disables `requires_grad` on all model weights so PyTorch stores only
        activation graphs (fitting `gphyt-XL` in `bfloat16` on 8 GB VRAM).
        For each target physical observable `Phi_m(y_hat)`, accumulates the mean
        signed gradient `E[d Phi_m / d a]` and mean causal attribution
        `E[a * d Phi_m / d a]`, plus a specificity ratio comparing target
        sensitivity against RMS sensitivity across all other observables so we
        prioritize clean, selective physical control knobs over generic noise units.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    d_mlp = model.attention_blocks[layers[0]].mlp.mlp[0].out_features
    n_obs = len(target_observables)
    # Accumulators per layer: shape (n_obs, d_mlp)
    grad_sum = {l: torch.zeros((n_obs, d_mlp), dtype=torch.float64) for l in layers}
    grad_abs_sum = {l: torch.zeros((n_obs, d_mlp), dtype=torch.float64) for l in layers}
    act_sum = {l: torch.zeros(d_mlp, dtype=torch.float64) for l in layers}
    act_sq = {l: torch.zeros(d_mlp, dtype=torch.float64) for l in layers}
    n_wins = 0

    for win in discovery_windows:
        x_in = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        last_frame = x_in[:, -1:]
        # Need requires_grad on input so autograd constructs activation graph through frozen weights.
        x_in = x_in.detach().requires_grad_(True)

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for l in layers:
            _, _, gelu, _ = get_mlp_modules(model, l)

            def _make_cap(li: int):
                def _cap(_m, _inp, out):
                    out.retain_grad()
                    captured[li] = out

                return _cap

            handles.append(gelu.register_forward_hook(_make_cap(l)))

        y_hat = model(x_in)
        scalars = compute_global_observable_scalars(y_hat, last_input_frame=last_frame)

        # Accumulate neuron activation moments once per window.
        with torch.no_grad():
            for l in layers:
                flat = captured[l].detach().reshape(-1, d_mlp).to(torch.float64).cpu()
                act_sum[l] += flat.mean(dim=0)
                act_sq[l] += flat.pow(2).mean(dim=0)

        # Backpropagate each scalar physical observable through the single retained graph.
        for oi, obs_name in enumerate(target_observables):
            for l in layers:
                if captured[l].grad is not None:
                    captured[l].grad.zero_()
            retain = oi < (n_obs - 1)
            scalars[obs_name].sum().backward(retain_graph=retain)
            for l in layers:
                g = captured[l].grad
                if g is not None:
                    # Sum gradient over all 512 tokens = exact derivative w.r.t. global additive steering!
                    g_tok_sum = g.detach().float().sum(dim=(0, 1, 2, 3)).to(torch.float64).cpu()
                    grad_sum[l][oi] += g_tok_sum
                    grad_abs_sum[l][oi] += g_tok_sum.abs()

        for h in handles:
            h.remove()
        captured.clear()
        del x_in, y_hat, scalars
        n_wins += 1
        if n_wins % 8 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute per-observable specificity-weighted score across ALL `(layer, neuron)` pairs.
    candidates_by_obs: Dict[str, List[Dict[str, Any]]] = {}
    neuron_stds: Dict[int, np.ndarray] = {}
    neuron_means: Dict[int, np.ndarray] = {}

    # Normalize each observable's sensitivity scale across all layers so collateral comparison is scale-free.
    raw_sens: Dict[int, np.ndarray] = {}
    for l in layers:
        mu = (act_sum[l] / max(n_wins, 1)).numpy()
        var = np.maximum((act_sq[l] / max(n_wins, 1)).numpy() - mu**2, 1e-12)
        sd = np.sqrt(var)
        neuron_means[l] = mu.astype(np.float32)
        neuron_stds[l] = sd.astype(np.float32)
        # Expected 1-sigma signed shift on each observable: (dPhi/da) * sigma_a
        mean_grad = (grad_sum[l] / max(n_wins, 1)).numpy()
        raw_sens[l] = mean_grad * sd[None, :]  # (n_obs, d_mlp)

    # Global per-observable RMS sensitivity across all neurons (used to normalize collateral score).
    all_sens_concat = np.concatenate([raw_sens[l] for l in layers], axis=1)  # (n_obs, L*d_mlp)
    obs_rms = np.sqrt(np.mean(all_sens_concat**2, axis=1, keepdims=True)) + 1e-12

    for oi, obs_name in enumerate(target_observables):
        scored: List[Dict[str, Any]] = []
        for l in layers:
            normed = np.abs(raw_sens[l]) / obs_rms  # (n_obs, d_mlp)
            target_mag = normed[oi]
            # Collateral = RMS normalized shift on all OTHER observables.
            other_mask = np.ones(n_obs, dtype=bool)
            other_mask[oi] = False
            collateral = np.sqrt(np.mean(normed[other_mask] ** 2, axis=0)) + 1e-6
            # Consistency: |mean signed grad| / (mean |grad| + eps) favors consistent sign across trajectories!
            consistency = np.abs(grad_sum[l][oi].numpy()) / (grad_abs_sum[l][oi].numpy() + 1e-12)
            # Composite screening score: strong target shift * sign consistency * specificity
            # (linear specificity weighting prevents generic low-specificity hubs from dominating).
            specificity = target_mag / collateral
            composite = target_mag * (0.5 + 0.5 * consistency) * np.clip(specificity, 0.1, 12.0)

            top_local = np.argsort(composite)[-top_k_per_observable:][::-1]
            for n_idx in top_local:
                ni = int(n_idx)
                scored.append(
                    {
                        "observable": obs_name,
                        "layer": int(l),
                        "neuron": ni,
                        "expected_1sigma_shift": float(raw_sens[l][oi, ni]),
                        "normalized_target_strength": float(target_mag[ni]),
                        "specificity_ratio": float(specificity[ni]),
                        "sign_consistency": float(consistency[ni]),
                        "composite_score": float(composite[ni]),
                        "neuron_mean": float(neuron_means[l][ni]),
                        "neuron_std": float(neuron_stds[l][ni]),
                    }
                )
        scored.sort(key=lambda d: d["composite_score"], reverse=True)
        # Keep top overall candidates PLUS top interior-circuit candidates (layers 4..L-5) so
        # multi-layer nonlinear dynamics (not only final-layer detokenizer writers) are always represented.
        max_l = max(layers) if layers else 0
        interior = [d for d in scored if 4 <= d["layer"] <= max(4, max_l - 4)]
        top_overall = scored[:top_k_per_observable]
        seen_ln = {(d["layer"], d["neuron"]) for d in top_overall}
        for d in interior[: max(2, top_k_per_observable // 2)]:
            if (d["layer"], d["neuron"]) not in seen_ln:
                top_overall.append(d)
                seen_ln.add((d["layer"], d["neuron"]))
        candidates_by_obs[obs_name] = top_overall

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_discovery_windows": n_wins,
        "layers": list(layers),
        "target_observables": list(target_observables),
        "candidates_by_observable": candidates_by_obs,
        "neuron_means": {str(l): neuron_means[l].tolist() for l in layers},
        "neuron_stds": {str(l): neuron_stds[l].tolist() for l in layers},
    }


def _residual_write_norm(model: nn.Module, layer: int, neuron_idx: int) -> float:
    """Euclidean norm `||W_down[:, neuron_idx]||_2` mapping neuron delta to residual-stream delta."""
    _, _, _, down_lin = get_mlp_modules(model, layer)
    return float(down_lin.weight[:, neuron_idx].detach().float().norm().item())


def _batch_forward_observables(
    model: nn.Module,
    x_batches: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    return_pixel_rms: bool = False,
) -> Any:
    """Run batched 1-step forward passes and return per-window observable dicts (and optional pixelwise RMS scales)."""
    out: List[Dict[str, float]] = []
    rms_sq_sum: Dict[str, float] = {k: 0.0 for k in STEERING_TARGET_OBSERVABLES}
    n_pix_batches = 0
    for xb_cpu in x_batches:
        xb = xb_cpu.to(device=device, dtype=dtype, non_blocking=True)
        ys = model(xb)
        if return_pixel_rms:
            obs_pix = compute_pixel_observables(ys, prev_frame=xb[:, -1:])
            bsz = xb.shape[0]
            for k in STEERING_TARGET_OBSERVABLES:
                rms_sq_sum[k] += float(obs_pix[k].pow(2).mean().item()) * bsz
            n_pix_batches += bsz
            sc_cpu = {k: obs_pix[k].mean(dim=(1, 2, 3)).detach().float().cpu().tolist() for k in STEERING_TARGET_OBSERVABLES}
        else:
            sc = compute_global_observable_scalars(ys, last_input_frame=xb[:, -1:])
            bsz = xb.shape[0]
            sc_cpu = {k: v.detach().float().cpu().tolist() for k, v in sc.items()}
        for bi in range(bsz):
            out.append({k: float(sc_cpu[k][bi]) for k in STEERING_TARGET_OBSERVABLES})
    if return_pixel_rms:
        pixel_rms = {
            k: max(float(np.sqrt(rms_sq_sum[k] / max(n_pix_batches, 1))), 1e-3)
            for k in STEERING_TARGET_OBSERVABLES
        }
        return out, pixel_rms
    return out


@torch.inference_mode()
def quick_val_score_candidate(
    model: nn.Module,
    val_windows: Sequence[TrajectoryWindow],
    layer: int,
    neuron_idx: int,
    neuron_std: float,
    target_observable: str,
    device: torch.device,
    dtype: torch.dtype,
    operating_alpha: float = 2.0,
    n_controls: int = 4,
    batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """Fast Validation-split screening score (zero test peeking) for candidate shortlisting.

    Local explanation:
        Evaluates +/-2 sigma monotonicity, target shift z-score against
        `n_controls` norm-matched random neurons, and 4-step rollout finiteness
        in ~10 batched forward passes (~1s on RTX 5070), avoiding running full
        M=30 confirmatory controls on discarded Validation candidates.
    """
    _, _, _, down_lin = get_mlp_modules(model, layer)
    w_down = down_lin.weight.detach().float()
    d_mlp = w_down.shape[1]
    target_res_norm = abs(operating_alpha) * max(neuron_std, 1e-6) * (float(w_down[:, neuron_idx].norm().item()) + 1e-12)

    x_batches = [
        torch.stack([w.x for w in val_windows[i : i + batch_size]], dim=0)
        for i in range(0, len(val_windows), batch_size)
    ]
    base_obs = _batch_forward_observables(model, x_batches, device, dtype)
    base_scale = abs(float(np.mean([b[target_observable] for b in base_obs]))) + 1e-3

    # +2 sigma and -2 sigma shifts.
    shifts = {}
    collat_pos = 1.0
    for sign, a in (("pos", operating_alpha), ("neg", -operating_alpha)):
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer, [neuron_idx], [float(a * neuron_std)], mode="add")
            obs_s = _batch_forward_observables(model, x_batches, device, dtype)
        shifts[sign] = float(np.mean([obs_s[i][target_observable] - base_obs[i][target_observable] for i in range(len(val_windows))]))
        if sign == "pos":
            collat_pos = float(
                np.mean(
                    [
                        np.mean(
                            [
                                abs(obs_s[i][k] - base_obs[i][k]) / (abs(base_obs[i][k]) + 1e-3)
                                for k in STEERING_TARGET_OBSERVABLES
                                if k != target_observable
                            ]
                        )
                        for i in range(len(val_windows))
                    ]
                )
            )
    # Require opposing sign under +alpha vs -alpha (bidirectional dial).
    bidir = 1.0 if (shifts["pos"] * shifts["neg"] < 0) else 0.25

    rng = np.random.default_rng(seed + layer * 31 + neuron_idx)
    avail = [i for i in range(d_mlp) if i != neuron_idx]
    ctrls = rng.choice(avail, size=min(n_controls, len(avail)), replace=False).tolist()
    ctrl_shifts: List[float] = []
    for cn in ctrls:
        delta_cn = target_res_norm / (float(w_down[:, cn].norm().item()) + 1e-12)
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer, [int(cn)], [delta_cn], mode="add")
            obs_c = _batch_forward_observables(model, x_batches, device, dtype)
        ctrl_shifts.append(float(np.mean([obs_c[i][target_observable] - base_obs[i][target_observable] for i in range(len(val_windows))])))

    perm = permutation_test_against_controls(shifts["pos"], ctrl_shifts, two_sided=True)
    # 4-step rollout finiteness check on first validation window.
    x_ar = val_windows[0].x.unsqueeze(0).to(device=device, dtype=dtype)
    finite = True
    with temporary_hooks(model) as hm:
        hm.intervene_steer_neurons(layer, [neuron_idx], [float(operating_alpha * neuron_std)], mode="add")
        for _ in range(4):
            yn = model(x_ar)
            if not torch.isfinite(yn).all():
                finite = False
                break
            x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)

    spec = (abs(shifts["pos"]) / base_scale) / (collat_pos + 1e-6)
    score = abs(perm["z_score"]) * bidir * float(np.clip(spec, 0.2, 8.0)) * (1.0 if finite else 0.0)
    return {"score": float(score), "z_score": float(perm["z_score"]), "specificity": float(spec), "finite": float(finite)}


@torch.inference_mode()
def validate_steered_neuron(
    model: nn.Module,
    test_windows: Sequence[TrajectoryWindow],
    layer: int,
    neuron_idx: int,
    neuron_std: float,
    neuron_mean: float,
    target_observable: str,
    device: torch.device,
    dtype: torch.dtype,
    alphas: Sequence[float] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
    operating_alpha: float = 2.0,
    n_random_controls: int = 30,
    rollout_steps: int = 10,
    steering_mode: str = "add",
    batch_size: int = 4,
    seed: int = 42,
    layer_neuron_means: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run full preregistered H6 causal validation for a single native neuron on held-out trajectories.

    Global context:
        Evaluates all 5 preregistered H6 criteria with rigorous scientific controls:
          (1) Dose-response monotonicity over `alphas` (|rho| >= 0.85, p < 0.01)
          (2) Exact norm-matched random-neuron (M) & random-direction (M) controls
              with Phipson & Smyth (2010) non-parametric permutation p, Shapiro-Wilk
              normality diagnostics, robust z / ratio-to-max-control, and parametric
              Student-t p_t (flagged whenever control normality is violated)
          (3) Physically scale-safe target-to-collateral specificity (normalized by
              pixelwise RMS of each observable across baseline test frames so
              zero-mean periodic vorticity never blows up, aggregated identically
              at the trajectory level for target and controls) & multi-window
              10-step rollout finiteness + bounded-drift stability
          (4) Active-channel multi-window 2x2 localized patch steering concentration
              + step-3 propagation halo check + explicit architectural triviality
              flag when `layer == num_layers - 1`
          (5) Signed counterfactual activation patching (same-dataset pairs,
              requiring positive shift toward high-Phi donor) & full top-50%
              high-firing mean-ablation necessity clamping random control neurons
              to their actual Discovery means (never 0.0) in the predicted direction.
    """
    num_layers = len(model.attention_blocks)
    is_final_layer = bool(layer == num_layers - 1)
    _, _, _, down_lin = get_mlp_modules(model, layer)
    w_down = down_lin.weight.detach().float()  # (d_model, d_mlp)
    d_mlp = w_down.shape[1]
    target_col_norm = float(w_down[:, neuron_idx].norm().item()) + 1e-12
    target_res_delta_norm = abs(operating_alpha) * max(neuron_std, 1e-6) * target_col_norm

    # Pre-stack windows into compact CPU mini-batches for fast GPU throughput.
    x_batches: List[torch.Tensor] = [
        torch.stack([w.x for w in test_windows[i : i + batch_size]], dim=0)
        for i in range(0, len(test_windows), batch_size)
    ]
    traj_ids: List[str] = [w.unique_traj_key for w in test_windows]

    # Compute baseline (alpha=0) 1-step observables AND physically scale-safe pixelwise RMS denominators.
    base_obs_per_win, obs_rms_scales = _batch_forward_observables(
        model, x_batches, device, dtype, return_pixel_rms=True
    )
    target_rms_scale = obs_rms_scales[target_observable]

    # Record per-window natural activation of target neuron (and fallback control means if not passed).
    win_act_strength: List[float] = []
    win_act_signed_mean: List[float] = []
    layer_mean_accum = torch.zeros(d_mlp, dtype=torch.float64) if layer_neuron_means is None else None
    n_mean_wins = 0
    with temporary_hooks(model) as hm:
        c_b = hm.record_mlp_activations(layers=[layer], to_cpu=True)
        for xb_cpu in x_batches:
            xb = xb_cpu.to(device=device, dtype=dtype, non_blocking=True)
            _ = model(xb)
            a_all = c_b["post"][layer].float()  # (B, Tp, Hp, Wp, d_mlp)
            a_n = a_all[..., neuron_idx]
            win_act_strength.extend(a_n.abs().mean(dim=(1, 2, 3)).tolist())
            win_act_signed_mean.extend(a_n.mean(dim=(1, 2, 3)).tolist())
            if layer_mean_accum is not None:
                layer_mean_accum += a_all.to(torch.float64).mean(dim=(1, 2, 3)).sum(dim=0)
                n_mean_wins += a_all.shape[0]
    if layer_neuron_means is not None:
        ctrl_means_arr = np.asarray(layer_neuron_means, dtype=np.float64)
    else:
        ctrl_means_arr = (layer_mean_accum / max(n_mean_wins, 1)).numpy()

    def _window_collateral_rms(obs_s: Sequence[Dict[str, float]]) -> List[float]:
        """Compute per-window mean RMS-normalized collateral shift on all non-target observables."""
        collat_list: List[float] = []
        for wi, sc in enumerate(obs_s):
            others = [
                abs(sc[k] - base_obs_per_win[wi][k]) / obs_rms_scales[k]
                for k in STEERING_TARGET_OBSERVABLES
                if k != target_observable
            ]
            collat_list.append(float(np.mean(others)))
        return collat_list

    # 1. Dose-response sweep over `alphas`.
    dose_curve: List[Dict[str, Any]] = []
    for alpha in alphas:
        delta = float(alpha * neuron_std) if steering_mode == "add" else float(neuron_mean + alpha * neuron_std)
        with temporary_hooks(model) as hm:
            if abs(alpha) > 1e-12:
                hm.intervene_steer_neurons(layer, [neuron_idx], [delta], mode=steering_mode)
            obs_s = _batch_forward_observables(model, x_batches, device, dtype)
        win_shifts = [obs_s[wi][target_observable] - base_obs_per_win[wi][target_observable] for wi in range(len(test_windows))]
        win_collaterals = _window_collateral_rms(obs_s)
        _, traj_shifts = aggregate_by_trajectory(win_shifts, traj_ids)
        _, traj_collat = aggregate_by_trajectory(win_collaterals, traj_ids)
        dose_curve.append(
            {
                "alpha": float(alpha),
                "target_shift_ci": paired_bootstrap_ci(traj_shifts),
                "collateral_rel_ci": paired_bootstrap_ci(traj_collat),
                "traj_shifts": traj_shifts,
            }
        )

    # Monotonicity Spearman correlation across dose levels.
    alpha_vals = [d["alpha"] for d in dose_curve]
    shift_means = [d["target_shift_ci"]["mean"] for d in dose_curve]
    rho_mono, p_mono = spearmanr(alpha_vals, shift_means)

    # Operating-point shift & physically scaled trajectory-level specificity ratio.
    op_entry = min(dose_curve, key=lambda d: abs(d["alpha"] - operating_alpha))
    op_target_shift = float(op_entry["target_shift_ci"]["mean"])
    op_rel_target_rms = abs(op_target_shift) / target_rms_scale
    op_specificity = float(op_rel_target_rms / (op_entry["collateral_rel_ci"]["mean"] + 1e-6))

    # 2. Exact norm-matched controls: M random neurons & M random unit directions in `layer`.
    rng = np.random.default_rng(seed + layer * 97 + neuron_idx)
    avail = [i for i in range(d_mlp) if i != neuron_idx]
    ctrl_neurons = rng.choice(avail, size=min(n_random_controls, len(avail)), replace=False).tolist()

    rand_neuron_shifts: List[float] = []
    rand_neuron_specs: List[float] = []
    for cn in ctrl_neurons:
        cn_col_norm = float(w_down[:, cn].norm().item()) + 1e-12
        delta_cn = target_res_delta_norm / cn_col_norm
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer, [int(cn)], [delta_cn], mode="add")
            obs_s = _batch_forward_observables(model, x_batches, device, dtype)
        w_sh = [obs_s[wi][target_observable] - base_obs_per_win[wi][target_observable] for wi in range(len(test_windows))]
        w_co = _window_collateral_rms(obs_s)
        _, t_sh = aggregate_by_trajectory(w_sh, traj_ids)
        _, t_co = aggregate_by_trajectory(w_co, traj_ids)
        m_sh = float(np.mean(t_sh))
        rand_neuron_shifts.append(m_sh)
        rel_t = abs(m_sh) / target_rms_scale
        rand_neuron_specs.append(float(rel_t / (float(np.mean(t_co)) + 1e-6)))

    rand_dir_shifts: List[float] = []
    rand_dir_specs: List[float] = []
    w_down_cpu = w_down.cpu()
    for _ in range(n_random_controls):
        r_vec = torch.from_numpy(rng.standard_normal(d_mlp).astype(np.float32))
        r_vec = r_vec / (r_vec.norm() + 1e-12)
        res_norm_r = float(torch.matmul(w_down_cpu, r_vec).norm().item()) + 1e-12
        scale_r = target_res_delta_norm / res_norm_r
        with temporary_hooks(model) as hm:
            hm.intervene_add_direction(layer, r_vec, scale=scale_r)
            obs_s = _batch_forward_observables(model, x_batches, device, dtype)
        w_sh = [obs_s[wi][target_observable] - base_obs_per_win[wi][target_observable] for wi in range(len(test_windows))]
        w_co = _window_collateral_rms(obs_s)
        _, t_sh = aggregate_by_trajectory(w_sh, traj_ids)
        _, t_co = aggregate_by_trajectory(w_co, traj_ids)
        m_sh = float(np.mean(t_sh))
        rand_dir_shifts.append(m_sh)
        rel_t = abs(m_sh) / target_rms_scale
        rand_dir_specs.append(float(rel_t / (float(np.mean(t_co)) + 1e-6)))

    perm_vs_neurons = permutation_test_against_controls(op_target_shift, rand_neuron_shifts, two_sided=True)
    perm_vs_dirs = permutation_test_against_controls(op_target_shift, rand_dir_shifts, two_sided=True)
    spec_p95_ctrl = float(np.quantile(rand_neuron_specs + rand_dir_specs, 0.95))

    # 3. Spatially-localized 2x2 patch steering test across multiple windows (active channels ONLY!)
    # plus 3-step autoregressive halo-expansion check to verify physical propagation.
    win0 = test_windows[0]
    x0 = win0.x.unsqueeze(0).to(device=device, dtype=dtype)
    with temporary_hooks(model) as hm:
        c0 = hm.record_mlp_activations(layers=[layer], to_cpu=True)
        _ = model(x0)
    _, tp, hp, wp, _ = c0["post"][layer].shape
    patch_h = win0.x.shape[1] // hp
    patch_w = win0.x.shape[2] // wp
    cy, cx = hp // 2, wp // 2
    y_lo, y_hi = max(0, cy - 1), min(hp, cy + 1)
    x_lo, x_hi = max(0, cx - 1), min(wp, cx + 1)
    spatial_mask = torch.zeros((1, tp, hp, wp, 1), dtype=torch.float32)
    spatial_mask[:, :, y_lo:y_hi, x_lo:x_hi, :] = 1.0
    py0, py1 = max(0, (y_lo - 1) * patch_h), min(win0.x.shape[1], (y_hi + 1) * patch_h)
    px0, px1 = max(0, (x_lo - 1) * patch_w), min(win0.x.shape[2], (x_hi + 1) * patch_w)
    halo_area_frac = float(((py1 - py0) * (px1 - px0)) / float(win0.x.shape[1] * win0.x.shape[2]))

    delta_op = float(operating_alpha * neuron_std)
    loc_win_indices = sorted({int(i) for i in np.linspace(0, len(test_windows) - 1, min(6, len(test_windows)), dtype=int)})
    loc_fracs: List[float] = []
    loc_step3_fracs: List[float] = []
    for lwi in loc_win_indices:
        lw = test_windows[lwi]
        act_ch = list(lw.active_channels)
        lx = lw.x.unsqueeze(0).to(device=device, dtype=dtype)
        base_p = model(lx).detach().float().cpu()
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer, [neuron_idx], [delta_op], mode="add", spatial_mask=spatial_mask)
            loc_p = model(lx).detach().float().cpu()
        diff_loc = (loc_p[..., act_ch] - base_p[..., act_ch]).pow(2).sum(dim=-1)[0, 0]
        loc_fracs.append(float(diff_loc[py0:py1, px0:px1].sum().item() / (diff_loc.sum().item() + 1e-12)))

        # Step-1-only localized perturbation propagated through 2 unsteered autoregressive steps (step 3 halo).
        x_b_ar = lx.clone()
        x_l_ar = lx.clone()
        for step_k in range(3):
            yb = model(x_b_ar)
            if step_k == 0:
                with temporary_hooks(model) as hm:
                    hm.intervene_steer_neurons(layer, [neuron_idx], [delta_op], mode="add", spatial_mask=spatial_mask)
                    yl = model(x_l_ar)
            else:
                yl = model(x_l_ar)
            x_b_ar = torch.cat([x_b_ar[:, 1:], yb], dim=1)
            x_l_ar = torch.cat([x_l_ar[:, 1:], yl], dim=1)
        diff_s3 = (yl.detach().float().cpu()[..., act_ch] - yb.detach().float().cpu()[..., act_ch]).pow(2).sum(dim=-1)[0, 0]
        loc_step3_fracs.append(float(diff_s3[py0:py1, px0:px1].sum().item() / (diff_s3.sum().item() + 1e-12)))

    local_energy_frac = float(np.mean(loc_fracs))
    local_step3_energy_frac = float(np.mean(loc_step3_fracs))
    spatial_enrichment = float(local_energy_frac / max(halo_area_frac, 1e-6))

    # 4. Multi-window autoregressive rollout stability (checks BOTH finiteness AND bounded drift <= 10x base).
    rollout_base_obs, rollout_pos_obs, rollout_neg_obs = [], [], []
    rollout_finite = True
    rollout_bounded = True
    max_rollout_ratio = 1.0
    n_roll = max(1, int(rollout_steps))
    roll_win_indices = sorted({int(i) for i in np.linspace(0, len(test_windows) - 1, min(4, len(test_windows)), dtype=int)})
    for r_idx_pos, rwi in enumerate(roll_win_indices):
        xr0 = test_windows[rwi].x.unsqueeze(0).to(device=device, dtype=dtype)
        base_max_abs = 1.0
        for sign_label, alpha_r in (("base", 0.0), ("pos", operating_alpha), ("neg", -operating_alpha)):
            x_ar = xr0.clone()
            seq_vals: List[float] = []
            max_abs_here = 0.0
            with temporary_hooks(model) as hm:
                if abs(alpha_r) > 1e-12:
                    hm.intervene_steer_neurons(layer, [neuron_idx], [float(alpha_r * neuron_std)], mode="add")
                for _ in range(n_roll):
                    yn = model(x_ar)
                    if not torch.isfinite(yn).all():
                        rollout_finite = False
                        rollout_bounded = False
                        break
                    max_abs_here = max(max_abs_here, float(yn.detach().float().abs().max().item()))
                    if r_idx_pos == 0:
                        sc = compute_global_observable_scalars(yn, last_input_frame=x_ar[:, -1:])
                        seq_vals.append(float(sc[target_observable].item()))
                    x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
            if sign_label == "base":
                base_max_abs = max(1.0, max_abs_here)
                if r_idx_pos == 0:
                    rollout_base_obs = seq_vals
            else:
                ratio_here = max_abs_here / base_max_abs
                max_rollout_ratio = max(max_rollout_ratio, ratio_here)
                if ratio_here > 10.0:
                    rollout_bounded = False
                if r_idx_pos == 0:
                    if sign_label == "pos":
                        rollout_pos_obs = seq_vals
                    else:
                        rollout_neg_obs = seq_vals

    # 5A. Signed Counterfactual Activation Patching across same-dataset (high-Phi -> low-Phi) window pairs.
    # Patching a high-Phi donor's activation into a low-Phi recipient MUST move Phi UPWARD (`patch_shift > 0`).
    ds_to_win_idx: Dict[str, List[int]] = {}
    for wi, w in enumerate(test_windows):
        ds_to_win_idx.setdefault(w.dataset_name, []).append(wi)
    patch_pairs: List[Tuple[int, int]] = []
    for ds_name, idxs in sorted(ds_to_win_idx.items()):
        if len(idxs) >= 2:
            vals_ds = [base_obs_per_win[i][target_observable] for i in idxs]
            hi_local = idxs[int(np.argmax(vals_ds))]
            lo_local = idxs[int(np.argmin(vals_ds))]
            if hi_local != lo_local:
                patch_pairs.append((hi_local, lo_local))
    if not patch_pairs:
        obs_vals_test = [b[target_observable] for b in base_obs_per_win]
        patch_pairs.append((int(np.argmax(obs_vals_test)), int(np.argmin(obs_vals_test))))

    n_patch_ctrl = min(20, len(ctrl_neurons))
    target_pair_shifts: List[float] = []
    ctrl_pair_shifts_mat: List[List[float]] = [[] for _ in range(n_patch_ctrl)]
    for hi_wi, lo_wi in patch_pairs[:3]:
        x_hi = test_windows[hi_wi].x.unsqueeze(0).to(device=device, dtype=dtype)
        x_lo = test_windows[lo_wi].x.unsqueeze(0).to(device=device, dtype=dtype)
        with temporary_hooks(model) as hm:
            c_hi = hm.record_mlp_activations(layers=[layer], to_cpu=True)
            _ = model(x_hi)
        donor_act = c_hi["post"][layer][..., neuron_idx]
        with temporary_hooks(model) as hm:
            hm.intervene_patch_neuron(layer, neuron_idx, donor_act)
            y_patched = model(x_lo)
        target_pair_shifts.append(
            float(
                compute_global_observable_scalars(y_patched, last_input_frame=x_lo[:, -1:])[target_observable].item()
                - base_obs_per_win[lo_wi][target_observable]
            )
        )
        for ci_p, cn in enumerate(ctrl_neurons[:n_patch_ctrl]):
            donor_cn = c_hi["post"][layer][..., int(cn)]
            with temporary_hooks(model) as hm:
                hm.intervene_patch_neuron(layer, int(cn), donor_cn)
                y_p_cn = model(x_lo)
            ctrl_pair_shifts_mat[ci_p].append(
                float(
                    compute_global_observable_scalars(y_p_cn, last_input_frame=x_lo[:, -1:])[target_observable].item()
                    - base_obs_per_win[lo_wi][target_observable]
                )
            )
    patch_shift = float(np.mean(target_pair_shifts))
    rand_patch_shifts = [float(np.mean(col)) for col in ctrl_pair_shifts_mat]
    # One-sided signed test: patching high-Phi donor into low-Phi recipient must shift Phi POSITIVELY (> 0).
    perm_patch = permutation_test_against_controls(patch_shift, rand_patch_shifts, two_sided=False)

    # 5B. Signed Controlled Mean-Ablation Necessity across ALL top-50% highest-firing test windows,
    # clamping EVERY random control neuron to its actual Discovery mean (never 0.0!).
    order_fire = np.argsort(win_act_strength)[::-1]
    top_fire_idx = order_fire[: max(1, len(order_fire) // 2)].tolist()
    top_x_batches = [
        torch.stack([test_windows[i].x for i in top_fire_idx[j : j + batch_size]], dim=0)
        for j in range(0, len(top_fire_idx), batch_size)
    ]
    top_base_vals = [base_obs_per_win[i][target_observable] for i in top_fire_idx]
    nat_mean_top = float(np.mean([win_act_signed_mean[i] for i in top_fire_idx]))
    # Predicted causal sign of clamping to `neuron_mean`: sign((neuron_mean - nat_mean_top) * op_target_shift).
    pred_ablate_sign = float(np.sign((neuron_mean - nat_mean_top) * op_target_shift))
    if abs(pred_ablate_sign) < 0.5:
        pred_ablate_sign = float(-np.sign(op_target_shift)) if abs(op_target_shift) > 0 else 1.0

    with temporary_hooks(model) as hm:
        hm.intervene_steer_neurons(layer, [neuron_idx], [neuron_mean], mode="clamp")
        obs_abl = _batch_forward_observables(model, top_x_batches, device, dtype)
    ablate_shifts = [obs_abl[j][target_observable] - top_base_vals[j] for j in range(len(top_base_vals))]
    mean_ablate_shift = float(np.mean(ablate_shifts))
    signed_ablate_shift = float(mean_ablate_shift * pred_ablate_sign)

    # Use at least 25 random controls (when available) so exact one-sided permutation p_min = 1/26 = 0.0385 < 0.05.
    n_abl_ctrl = min(25, len(ctrl_neurons))
    rand_ablate_shifts: List[float] = []
    for cn in ctrl_neurons[:n_abl_ctrl]:
        cn_mean = float(ctrl_means_arr[int(cn)])
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer, [int(cn)], [cn_mean], mode="clamp")
            obs_ra = _batch_forward_observables(model, top_x_batches, device, dtype)
        rand_ablate_shifts.append(
            float(np.mean([obs_ra[j][target_observable] - top_base_vals[j] for j in range(len(top_base_vals))]))
        )
    # Test necessity in the predicted causal direction (`signed_ablate_shift > 0`).
    perm_ablate = permutation_test_against_controls(
        signed_ablate_shift, [s * pred_ablate_sign for s in rand_ablate_shifts], two_sided=False
    )

    # Strict preregistered H6 pass criteria (with explicit normality & direction enforcement).
    c1_monotonic = bool(abs(float(rho_mono)) >= 0.85 and float(p_mono) < 0.01)
    # C2 requires distribution-free permutation p < 0.05, |z| > 1.5, AND either valid normal Student-t < 0.001
    # or (when controls fail Shapiro-Wilk normality) strict exceedance of all M random controls (`ratio_to_max > 1.0`).
    c2_rn_ok = bool(
        abs(perm_vs_neurons["z_score"]) > 1.5
        and perm_vs_neurons["p_value"] < 0.05
        and (perm_vs_neurons["p_value_t"] < 0.001 if perm_vs_neurons["controls_normal"] else perm_vs_neurons["ratio_to_max_control"] > 1.0)
    )
    c2_rd_ok = bool(
        abs(perm_vs_dirs["z_score"]) > 1.5
        and perm_vs_dirs["p_value"] < 0.05
        and (perm_vs_dirs["p_value_t"] < 0.001 if perm_vs_dirs["controls_normal"] else perm_vs_dirs["ratio_to_max_control"] > 1.0)
    )
    c2_controls = bool(c2_rn_ok and c2_rd_ok)
    c3_spec_rollout = bool(rollout_finite and rollout_bounded and op_specificity > spec_p95_ctrl)
    c4_locality = bool(local_energy_frac >= 0.60)
    # C5 requires predicted physical direction (`> 0`) AND statistical significance vs controls.
    c5_patch_ok = bool(patch_shift > 0.0 and perm_patch["z_score"] > 2.0 and perm_patch["p_value"] < 0.05)
    c5_ablate_ok = bool(signed_ablate_shift > 0.0 and perm_ablate["z_score"] > 2.0 and perm_ablate["p_value"] < 0.05)
    c5_necessity_or_patch = bool(c5_patch_ok or c5_ablate_ok)
    passes_all_h6 = bool(c1_monotonic and c2_controls and c3_spec_rollout and c4_locality and c5_necessity_or_patch)
    # Deep-interior broadcast knob classification (post-hoc descriptive category for L < L_max).
    passes_h6_broadcast = bool(
        c1_monotonic and c2_controls and c3_spec_rollout and c5_necessity_or_patch and spatial_enrichment >= 2.0
    )

    return {
        "layer": int(layer),
        "neuron": int(neuron_idx),
        "target_observable": target_observable,
        "is_final_layer_trivial_locality": is_final_layer,
        "neuron_mean": float(neuron_mean),
        "neuron_std": float(neuron_std),
        "operating_alpha": float(operating_alpha),
        "residual_delta_norm": float(target_res_delta_norm),
        "target_pixel_rms_scale": float(target_rms_scale),
        "dose_curve": dose_curve,
        "monotonicity_spearman_rho": float(rho_mono),
        "monotonicity_p_value": float(p_mono),
        "operating_target_shift": op_target_shift,
        "operating_target_shift_rms_frac": float(op_rel_target_rms),
        "operating_specificity_ratio": op_specificity,
        "control_specificity_p95": spec_p95_ctrl,
        "vs_random_neurons": perm_vs_neurons,
        "vs_random_directions": perm_vs_dirs,
        "random_neuron_shifts": rand_neuron_shifts,
        "random_direction_shifts": rand_dir_shifts,
        "localized_patch_energy_frac": local_energy_frac,
        "localized_step3_energy_frac": local_step3_energy_frac,
        "n_locality_windows": len(loc_win_indices),
        "halo_area_frac": halo_area_frac,
        "spatial_enrichment": spatial_enrichment,
        "rollout_finite": rollout_finite,
        "rollout_bounded": rollout_bounded,
        "rollout_max_abs_ratio": float(max_rollout_ratio),
        "n_rollout_windows": len(roll_win_indices),
        "rollout_base": rollout_base_obs,
        "rollout_pos": rollout_pos_obs,
        "rollout_neg": rollout_neg_obs,
        "counterfactual_patch_shift": patch_shift,
        "n_patch_pairs": len(patch_pairs[:3]),
        "counterfactual_patch_vs_random": perm_patch,
        "mean_ablation_shift_ci": paired_bootstrap_ci(ablate_shifts),
        "mean_ablation_predicted_sign": pred_ablate_sign,
        "mean_ablation_signed_shift": signed_ablate_shift,
        "n_ablation_windows": len(top_fire_idx),
        "mean_ablation_vs_random": perm_ablate,
        "criteria": {
            "c1_monotonic": c1_monotonic,
            "c2_vs_controls": c2_controls,
            "c3_spec_and_rollout": c3_spec_rollout,
            "c4_spatial_locality": c4_locality,
            "c5_patch_ok": c5_patch_ok,
            "c5_ablate_ok": c5_ablate_ok,
            "c5_necessity_or_patch": c5_necessity_or_patch,
            "passes_all_h6": passes_all_h6,
            "passes_h6_broadcast": passes_h6_broadcast,
        },
    }


@torch.inference_mode()
def run_synthetic_pde_counterfactual_probes(
    model: nn.Module,
    verified_neurons: Sequence[Dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    alphas: Sequence[float] = (-3.0, 0.0, 3.0),
) -> Dict[str, Any]:
    """Probe top verified neurons on controlled analytical PDEs (Lamb-Oseen, multi-dt, shock, shear, plume).

    Global context:
        Provides ground-truth analytical physics counterfactuals independent of
        The Well HDF5 test splits (preregistration Section 2.1 & H6 Bonus),
        confirming whether a neuron's activation tracks analytical PDE invariants
        (e.g., dt stride {1, 2, 4, 8} or vortex circulation) AND causally steers
        the analytical solution in the predicted direction.
    """
    from gphyt_interp.data_loader import SyntheticPhysicsGenerator

    gen = SyntheticPhysicsGenerator(height=256, width=128, n_steps=4)
    stimuli: Dict[str, torch.Tensor] = {
        "lamb_oseen_vortex_pos": gen.lamb_oseen_vortex(circulation=2.0, advect_vx=0.2, dt=0.05),
        "lamb_oseen_vortex_neg": gen.lamb_oseen_vortex(circulation=-2.0, advect_vx=0.2, dt=0.05),
        "planar_shock": gen.planar_shock(jump=2.0, speed=0.35, dt=0.05),
        "kelvin_helmholtz_shear": gen.shear_layer(shear_amp=1.2, wave_amp=0.10, dt=0.05),
        "buoyant_plume": gen.thermal_plume(buoyancy_amp=1.5, rise_speed=0.25, dt=0.05),
        "dt_stride_1": gen.lamb_oseen_vortex(circulation=1.5, advect_vx=0.35, dt=0.02),
        "dt_stride_2": gen.lamb_oseen_vortex(circulation=1.5, advect_vx=0.35, dt=0.04),
        "dt_stride_4": gen.lamb_oseen_vortex(circulation=1.5, advect_vx=0.35, dt=0.08),
        "dt_stride_8": gen.lamb_oseen_vortex(circulation=1.5, advect_vx=0.35, dt=0.16),
    }

    probe_results: List[Dict[str, Any]] = []
    for entry in verified_neurons:
        layer = int(entry["layer"])
        neuron = int(entry["neuron"])
        n_std = float(entry["neuron_std"])
        obs_name = str(entry["target_observable"])

        per_stim: Dict[str, Any] = {}
        dt_activations: List[Tuple[int, float]] = []
        for s_name, seq_x in stimuli.items():
            x = seq_x.unsqueeze(0).to(device=device, dtype=dtype)
            with temporary_hooks(model) as hm:
                c = hm.record_mlp_activations(layers=[layer], to_cpu=True)
                y0 = model(x)
            mean_act = float(c["post"][layer][..., neuron].float().mean().item())
            base_val = float(compute_global_observable_scalars(y0, last_input_frame=x[:, -1:])[obs_name].item())
            if s_name.startswith("dt_stride_"):
                dt_activations.append((int(s_name.split("_")[-1]), mean_act))

            steered_vals: Dict[str, float] = {}
            for a in alphas:
                if abs(a) < 1e-12:
                    steered_vals[f"{a:+.1f}"] = base_val
                    continue
                with temporary_hooks(model) as hm:
                    hm.intervene_steer_neurons(layer, [neuron], [float(a * n_std)], mode="add")
                    ys = model(x)
                steered_vals[f"{a:+.1f}"] = float(
                    compute_global_observable_scalars(ys, last_input_frame=x[:, -1:])[obs_name].item()
                )
            per_stim[s_name] = {
                "mean_activation": mean_act,
                "base_observable": base_val,
                "steered_observable": steered_vals,
                "delta_pos_minus_neg": float(steered_vals[f"{max(alphas):+.1f}"] - steered_vals[f"{min(alphas):+.1f}"]),
            }

        dt_strides = [t[0] for t in dt_activations]
        dt_acts = [t[1] for t in dt_activations]
        dt_rho, _ = spearmanr(dt_strides, dt_acts)
        probe_results.append(
            {
                "layer": layer,
                "neuron": neuron,
                "target_observable": obs_name,
                "dt_activation_spearman_rho": float(dt_rho) if np.isfinite(dt_rho) else 0.0,
                "dt_activations": dict(dt_activations),
                "stimuli": per_stim,
            }
        )
    return {"probes": probe_results}
