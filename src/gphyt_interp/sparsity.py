"""
Pillar 1: Functional sparsity sweeps, privileged-basis controls, and Lie-algebra rotational recovery.

Global context:
    Directly implements Goodfire's sparsification methodology
    (`Neurons as an Interpretable Basis`, §2) and Cammarata's rotational-recovery
    experiment (`Neural Networks Are Already Clean`, §What Dictionaries Learn)
    for GPhyT's dense GELU MLPs:
      1. Per-layer Top-K mean-ablation & central percentile-band mean-ablation
      2. Exact controls: Complement-K, Random-K, Haar-Random Orthogonal Q-Top-K, PCA-Top-K
      3. Multi-step autoregressive rollout error under sparsification
      4. Lie-algebra matrix-exponential orthogonal rotation optimization
         (`R = Q_0 exp(A) in SO(d)`, `A = -A^T`) testing whether maximizing
         activation kurtosis lands back on the native neuron axes against
         `n_null=1000` Haar-random orthogonal draws (Mezzadri, 2007).
"""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import GPhyTNeuronHookManager, random_orthogonal_matrix, temporary_hooks
from gphyt_interp.observables import compute_physics_losses
from gphyt_interp.stats import aggregate_by_trajectory, holm_bonferroni, paired_bootstrap_ci, paired_wilcoxon_and_effect


@torch.inference_mode()
def estimate_discovery_neuron_baselines(
    model: nn.Module,
    discovery_windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    quantiles: Sequence[float] = (0.01, 0.03, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.99),
    max_tokens_for_quantiles: int = 2048,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Compute per-neuron Discovery means, stds, and percentile thresholds without test leakage.

    Local explanation:
        Streams batches across `discovery_windows` to accumulate exact float64
        mean/variance via sum and sum-of-squares, while reservoir-subsampling up
        to `max_tokens_for_quantiles` token vectors per layer for memory-safe
        quantile and PCA estimation even on `gphyt-XL` (`d_mlp=5120`, 32 layers).
    """
    d_mlp = model.attention_blocks[layers[0]].mlp.mlp[0].out_features
    sum_a = {l: torch.zeros(d_mlp, dtype=torch.float64) for l in layers}
    sum_sq = {l: torch.zeros(d_mlp, dtype=torch.float64) for l in layers}
    count_tok = 0

    # Keep evenly strided token samples per layer for quantile/PCA estimation; the stride is set from the
    # model's actual tokens per window (512 for gphyt-XL at 256x128) on the first window.
    stride: Optional[int] = None
    samples: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}

    for win in discovery_windows:
        x = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=layers, store_pre_gelu=False, to_cpu=True)
            _ = model(x)
        if stride is None:
            tok_per_win = cache["post"][layers[0]].numel() // d_mlp
            stride = max(1, (len(discovery_windows) * tok_per_win) // max_tokens_for_quantiles)
        for l in layers:
            flat = cache["post"][l].reshape(-1, d_mlp).to(torch.float64)
            sum_a[l] += flat.sum(dim=0)
            sum_sq[l] += flat.pow(2).sum(dim=0)
            sub = flat[::stride].to(torch.float32)
            if sub.numel() > 0:
                samples[l].append(sub)
        count_tok += cache["post"][layers[0]].numel() // d_mlp

    q_tensor = torch.tensor(list(quantiles), dtype=torch.float32)
    stats_out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in layers:
        mean = (sum_a[l] / max(count_tok, 1)).to(torch.float32)
        var = (sum_sq[l] / max(count_tok, 1) - mean.to(torch.float64).pow(2)).clamp_min(1e-12)
        std = torch.sqrt(var).to(torch.float32)
        mat = torch.cat(samples[l], dim=0)[:max_tokens_for_quantiles]
        # Compute quantiles along token axis (dim=0) -> shape (len(quantiles), d_mlp).
        q_vals = torch.quantile(mat, q_tensor, dim=0)
        stats_out[l] = {
            "mean": mean,
            "std": std,
            "quantiles": q_vals,
            "quantile_levels": q_tensor,
            "sample_matrix": mat,
        }
    return stats_out


def compute_pca_basis(sample_matrix: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Compute an exact orthonormal PCA basis `U` (`d_mlp x d_mlp`) from Discovery activations.

    Local explanation:
        Uses symmetric eigendecomposition `eigh` of the empirical covariance
        matrix (accelerated on CUDA when available), returning exact orthonormal
        columns ordered by descending variance (`U^T U = I`) orders of magnitude
        faster than full CPU SVD on `d_mlp = 5120`.
    """
    centered = (sample_matrix.float() - mean.float().unsqueeze(0))
    n_tok = max(1, centered.shape[0])
    if torch.cuda.is_available() and centered.shape[1] >= 1024:
        c_gpu = centered.to("cuda", non_blocking=True)
        cov = (c_gpu.T @ c_gpu) / float(n_tok)
        _, evecs = torch.linalg.eigh(cov)
        u = evecs.flip(dims=[1]).contiguous().cpu()
        del c_gpu, cov, evecs
        return u
    cov = (centered.T @ centered) / float(n_tok)
    _, evecs = torch.linalg.eigh(cov)
    return evecs.flip(dims=[1]).contiguous()


@torch.inference_mode()
def evaluate_model_on_windows(
    model: nn.Module,
    windows: Sequence[TrajectoryWindow],
    device: torch.device,
    dtype: torch.dtype,
    hook_setup_fn=None,
    rollout_steps: int = 1,
) -> Dict[str, Any]:
    """Evaluate 1-step or autoregressive rollout NMSE/MSE/VRMSE per window and per trajectory."""
    win_nmse: List[float] = []
    win_nmse_pooled: List[float] = []
    win_mse: List[float] = []
    win_vrmse: List[float] = []
    win_nmse_final: List[float] = []
    win_nmse_pooled_final: List[float] = []
    win_t0: List[int] = []
    traj_ids: List[str] = []
    ds_names: List[str] = []

    with temporary_hooks(model) as hm:
        if hook_setup_fn is not None:
            hook_setup_fn(hm)
        for win in windows:
            x_ar = win.x.unsqueeze(0).to(device=device, dtype=dtype)
            steps = min(rollout_steps, win.y.shape[0])
            preds = []
            for _ in range(steps):
                y_hat = model(x_ar)
                preds.append(y_hat)
                if steps > 1:
                    x_ar = torch.cat([x_ar[:, 1:], y_hat], dim=1)
            pred_seq = torch.cat(preds, dim=1)  # (1, steps, H, W, 5)
            target_seq = win.y[:steps].unsqueeze(0).to(device=device, dtype=torch.float32)
            losses = compute_physics_losses(pred_seq, target_seq, active_channels=win.active_channels)
            win_nmse.append(float(losses["nmse"].item()))
            win_nmse_pooled.append(float(losses["nmse_pooled"].item()))
            win_mse.append(float(losses["mse"].item()))
            win_vrmse.append(float(losses["vrmse"].item()))
            # Final rollout step alone (the 10-step reference metric) next to the all-frames average.
            last = compute_physics_losses(pred_seq[:, -1:], target_seq[:, -1:], active_channels=win.active_channels)
            win_nmse_final.append(float(last["nmse"].item()))
            win_nmse_pooled_final.append(float(last["nmse_pooled"].item()))
            win_t0.append(int(win.time_idx))
            traj_ids.append(win.unique_traj_key)
            ds_names.append(win.dataset_name)

    t_ids, t_nmse_ch = aggregate_by_trajectory(win_nmse, traj_ids)
    _, t_nmse_field = aggregate_by_trajectory(win_nmse_pooled, traj_ids)
    _, t_mse = aggregate_by_trajectory(win_mse, traj_ids)
    _, t_vrmse = aggregate_by_trajectory(win_vrmse, traj_ids)
    _, t_nmse_ch_final = aggregate_by_trajectory(win_nmse_final, traj_ids)
    _, t_nmse_field_final = aggregate_by_trajectory(win_nmse_pooled_final, traj_ids)
    # Use total-field-energy NMSE (`nmse_pooled`) as primary trajectory NMSE so quiescent initial frames
    # (e.g. rayleigh_benard t0=0 where u_x=u_y=0 identically) cannot trigger a 0/1e-6 division singularity,
    # while preserving official per-channel NMSE & VRMSE alongside exact MSE for full auditability.
    return {
        "trajectory_ids": t_ids,
        "traj_nmse": t_nmse_field,
        "traj_nmse_per_channel": t_nmse_ch,
        "traj_mse": t_mse,
        "traj_vrmse": t_vrmse,
        "nmse_ci": paired_bootstrap_ci(t_nmse_field),
        "nmse_per_channel_ci": paired_bootstrap_ci(t_nmse_ch),
        "mse_ci": paired_bootstrap_ci(t_mse),
        "vrmse_ci": paired_bootstrap_ci(t_vrmse),
        "n_windows": len(windows),
        "n_trajectories": len(t_ids),
        # Per-window raw values (audit 2026-12-06): enable t0 > 0 (developed-flow) re-aggregation and the
        # preregistered per-channel primary metric for every condition, not only the intact model.
        "traj_nmse_final_step": t_nmse_field_final,
        "traj_nmse_per_channel_final_step": t_nmse_ch_final,
        "window_traj_ids": traj_ids,
        "window_t0": win_t0,
        "win_nmse_per_channel": win_nmse,
        "win_nmse_pooled": win_nmse_pooled,
        "win_nmse_per_channel_final_step": win_nmse_final,
        "win_nmse_pooled_final_step": win_nmse_pooled_final,
    }


RAW_KEYS = (
    "traj_nmse", "traj_nmse_per_channel", "traj_nmse_final_step", "traj_nmse_per_channel_final_step",
    "win_nmse_per_channel", "win_nmse_pooled", "win_nmse_per_channel_final_step", "win_nmse_pooled_final_step",
)


def _raw_metrics(res: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the per-trajectory / per-window arrays of an evaluation result (for JSON storage)."""
    return {k: res[k] for k in RAW_KEYS}


def _mean_raw(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Average the raw arrays of several evaluations element-wise (used for the 3 Haar-random Q seeds)."""
    return {k: np.mean(np.asarray([r[k] for r in results]), axis=0).tolist() for k in RAW_KEYS}


def run_sparsity_and_privileged_basis_suite(
    model: nn.Module,
    discovery_windows: Sequence[TrajectoryWindow],
    test_windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    k_fractions: Sequence[float] = (0.01, 0.02, 0.05, 0.08, 0.10, 0.20, 0.50),
    orth_seeds: Sequence[int] = (101, 202, 303),
    rollout_steps: int = 1,
    include_pca: bool = True,
    use_mean_baseline: bool = True,
    pca_max_tokens: int = 8192,
) -> Dict[str, Any]:
    """Execute Pillar 1 Top-K, percentile-band, and privileged-basis control experiments.

    Audit 2026-12-06 additions: per-channel (preregistered primary) and per-window NMSE for EVERY condition,
    the preregistered `|a|` ranking (`native_abs`), a complement Wilcoxon + Holm, a K = 100 % rotation
    round-trip floor (identity and Haar Q) and a full-rank PCA basis from `pca_max_tokens` >= d_mlp tokens.
    """
    d_mlp = model.attention_blocks[layers[0]].mlp.mlp[0].out_features
    disc_stats = estimate_discovery_neuron_baselines(model, discovery_windows, layers, device, dtype, max_tokens_for_quantiles=pca_max_tokens)
    n_pca_tokens = int(disc_stats[layers[0]]["sample_matrix"].shape[0])

    # 1. Intact baseline on held-out test trajectories.
    intact = evaluate_model_on_windows(model, test_windows, device, dtype, hook_setup_fn=None, rollout_steps=rollout_steps)
    print(f"  [sparsity r={rollout_steps}] intact NMSE={intact['nmse_ci']['mean']:.5f} across {intact['n_trajectories']} trajs ({intact['n_windows']} wins)", flush=True)

    # 2. Evaluate PCA-Top-K first (if requested), pinning `pca_bases` on `device` in `dtype` (~1.56 GB
    # for XL bf16) during the sweep to eliminate 300+ GB of PCIe transfers, then freeing immediately.
    pca_res_by_frac: Dict[float, Optional[Dict[str, Any]]] = {float(f): None for f in k_fractions}
    if include_pca:
        pca_bases: Dict[int, torch.Tensor] = {}
        for l in layers:
            pca_bases[l] = compute_pca_basis(disc_stats[l]["sample_matrix"], disc_stats[l]["mean"]).to(device=device, dtype=dtype)
            del disc_stats[l]["sample_matrix"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for frac in k_fractions:
            k = max(1, int(round(d_mlp * frac)))

            def _pca_setup(hm: GPhyTNeuronHookManager, _k=k):
                for l in layers:
                    base = disc_stats[l]["mean"] if use_mean_baseline else None
                    hm.intervene_rotated_topk(l, _k, basis_q=pca_bases[l], baseline=base)

            pca_res_by_frac[float(frac)] = evaluate_model_on_windows(
                model, test_windows, device, dtype, _pca_setup, rollout_steps=rollout_steps
            )
        del pca_bases
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [sparsity r={rollout_steps}] PCA basis sweep complete.", flush=True)
    else:
        for l in layers:
            disc_stats[l].pop("sample_matrix", None)
        gc.collect()

    # 3. Evaluate Haar-random orthogonal Q-Top-K across all `k_fractions` ONE seed at a time,
    # pinned directly on `device` in `dtype` (~1.56 GB for XL bf16) for zero PCIe overhead.
    orth_traj_by_frac: Dict[float, List[List[float]]] = {float(f): [] for f in k_fractions}
    orth_raw_by_frac: Dict[float, List[Dict[str, Any]]] = {float(f): [] for f in k_fractions}
    for si, s in enumerate(orth_seeds):
        q_per_layer = {
            l: random_orthogonal_matrix(d_mlp, seed=s + 31 * l, device=device, dtype=dtype)
            for l in layers
        }
        for frac in k_fractions:
            k = max(1, int(round(d_mlp * frac)))

            def _orth_setup(hm: GPhyTNeuronHookManager, _k=k, _qs=q_per_layer):
                for l in layers:
                    base = disc_stats[l]["mean"] if use_mean_baseline else None
                    hm.intervene_rotated_topk(l, _k, basis_q=_qs[l], baseline=base)

            res_q = evaluate_model_on_windows(model, test_windows, device, dtype, _orth_setup, rollout_steps=rollout_steps)
            orth_traj_by_frac[float(frac)].append(res_q["traj_nmse"])
            orth_raw_by_frac[float(frac)].append(_raw_metrics(res_q))
        del q_per_layer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [sparsity r={rollout_steps}] Orth-Q seed {si + 1}/{len(orth_seeds)} complete.", flush=True)

    topk_results: List[Dict[str, Any]] = []
    raw_p_vs_rand: List[float] = []
    raw_p_vs_orth: List[float] = []
    raw_p_vs_pca: List[float] = []
    raw_p_vs_comp: List[float] = []
    pca_row_indices: List[int] = []

    for frac in k_fractions:
        k = max(1, int(round(d_mlp * frac)))
        # Native Top-K
        def _native_setup(hm: GPhyTNeuronHookManager, _k=k):
            for l in layers:
                base = disc_stats[l]["mean"] if use_mean_baseline else None
                hm.intervene_topk(l, _k, baseline=base, complement=False, random_mask=False)

        res_native = evaluate_model_on_windows(model, test_windows, device, dtype, _native_setup, rollout_steps=rollout_steps)

        # Native Top-K ranked by raw |a| (the ranking written in the preregistration).
        def _native_abs_setup(hm: GPhyTNeuronHookManager, _k=k):
            for l in layers:
                base = disc_stats[l]["mean"] if use_mean_baseline else None
                hm.intervene_topk(l, _k, baseline=base, complement=False, random_mask=False, rank_by_magnitude=True)

        res_native_abs = evaluate_model_on_windows(model, test_windows, device, dtype, _native_abs_setup, rollout_steps=rollout_steps)

        # Complement Top-K (ablate the top-K!)
        def _comp_setup(hm: GPhyTNeuronHookManager, _k=k):
            for l in layers:
                base = disc_stats[l]["mean"] if use_mean_baseline else None
                hm.intervene_topk(l, _k, baseline=base, complement=True, random_mask=False)

        res_comp = evaluate_model_on_windows(model, test_windows, device, dtype, _comp_setup, rollout_steps=rollout_steps)

        # Random-K neurons
        def _rand_setup(hm: GPhyTNeuronHookManager, _k=k):
            for l in layers:
                base = disc_stats[l]["mean"] if use_mean_baseline else None
                hm.intervene_topk(l, _k, baseline=base, complement=False, random_mask=True, seed=777)

        res_rand = evaluate_model_on_windows(model, test_windows, device, dtype, _rand_setup, rollout_steps=rollout_steps)

        orth_mean_traj = np.mean(np.asarray(orth_traj_by_frac[float(frac)]), axis=0).tolist()
        res_pca = pca_res_by_frac[float(frac)]

        # Statistical tests (control NMSE > native NMSE means native outperforms control).
        stat_vs_rand = paired_wilcoxon_and_effect(res_rand["traj_nmse"], res_native["traj_nmse"], alternative="greater")
        stat_vs_comp = paired_wilcoxon_and_effect(res_comp["traj_nmse"], res_native["traj_nmse"], alternative="greater")
        raw_p_vs_comp.append(stat_vs_comp["p_value"])
        stat_vs_orth = paired_wilcoxon_and_effect(orth_mean_traj, res_native["traj_nmse"], alternative="greater")
        stat_vs_pca = (
            paired_wilcoxon_and_effect(res_pca["traj_nmse"], res_native["traj_nmse"], alternative="two-sided")
            if res_pca is not None
            else None
        )
        raw_p_vs_rand.append(stat_vs_rand["p_value"])
        raw_p_vs_orth.append(stat_vs_orth["p_value"])
        if stat_vs_pca is not None:
            raw_p_vs_pca.append(stat_vs_pca["p_value"])
            pca_row_indices.append(len(topk_results))

        intact_mean = max(intact["nmse_ci"]["mean"], 1e-12)
        intact_mse_mean = max(intact["mse_ci"]["mean"], 1e-12)

        # Per-dataset NMSE ratio breakdown so high-error OOD datasets never mask ID dataset sensitivity.
        t_ids_ref = intact["trajectory_ids"]
        ds_set = sorted({tid.split(":", 1)[0] for tid in t_ids_ref})
        per_ds_ratios: Dict[str, Dict[str, float]] = {}
        for ds_n in ds_set:
            ds_idxs = [i for i, tid in enumerate(t_ids_ref) if tid.startswith(f"{ds_n}:")]
            if not ds_idxs:
                continue
            i_ds = max(float(np.mean([intact["traj_nmse"][i] for i in ds_idxs])), 1e-12)
            per_ds_ratios[ds_n] = {
                "intact_nmse": i_ds,
                "native_ratio": float(np.mean([res_native["traj_nmse"][i] for i in ds_idxs]) / i_ds),
                "orth_q_ratio": float(np.mean([orth_mean_traj[i] for i in ds_idxs]) / i_ds),
                "pca_ratio": float(np.mean([res_pca["traj_nmse"][i] for i in ds_idxs]) / i_ds) if res_pca else float("nan"),
                "random_k_ratio": float(np.mean([res_rand["traj_nmse"][i] for i in ds_idxs]) / i_ds),
                "complement_ratio": float(np.mean([res_comp["traj_nmse"][i] for i in ds_idxs]) / i_ds),
            }

        entry = {
            "k_fraction": float(frac),
            "k_neurons": int(k),
            "ablated_pct": round((1.0 - k / d_mlp) * 100.0, 2),
            "native_nmse": res_native["nmse_ci"],
            "native_ratio": float(res_native["nmse_ci"]["mean"] / intact_mean),
            "native_mse_ratio": float(res_native["mse_ci"]["mean"] / intact_mse_mean),
            "complement_nmse": res_comp["nmse_ci"],
            "complement_ratio": float(res_comp["nmse_ci"]["mean"] / intact_mean),
            "random_k_nmse": res_rand["nmse_ci"],
            "random_k_ratio": float(res_rand["nmse_ci"]["mean"] / intact_mean),
            "orth_q_nmse": paired_bootstrap_ci(orth_mean_traj),
            "orth_q_ratio": float(np.mean(orth_mean_traj) / intact_mean),
            "pca_nmse": res_pca["nmse_ci"] if res_pca else None,
            "pca_ratio": float(res_pca["nmse_ci"]["mean"] / intact_mean) if res_pca else None,
            "per_dataset_ratios": per_ds_ratios,
            "traj_native_nmse": res_native["traj_nmse"],
            "traj_complement_nmse": res_comp["traj_nmse"],
            "traj_random_k_nmse": res_rand["traj_nmse"],
            "traj_orth_q_nmse": orth_mean_traj,
            "traj_pca_nmse": res_pca["traj_nmse"] if res_pca else None,
            "stat_orth_minus_native": stat_vs_orth,
            "stat_rand_minus_native": stat_vs_rand,
            "stat_pca_minus_native": stat_vs_pca,
            "stat_comp_minus_native": stat_vs_comp,
            "native_abs_ratio": float(res_native_abs["nmse_ci"]["mean"] / intact_mean),
            "traj_native_abs_nmse": res_native_abs["traj_nmse"],
            # Raw per-trajectory / per-window arrays of every condition (per-channel primary metric included).
            "raw": {
                "native": _raw_metrics(res_native),
                "native_abs": _raw_metrics(res_native_abs),
                "complement": _raw_metrics(res_comp),
                "random_k": _raw_metrics(res_rand),
                "orth_q": _mean_raw(orth_raw_by_frac[float(frac)]),
                "pca": _raw_metrics(res_pca) if res_pca else None,
            },
        }
        topk_results.append(entry)

    # Apply Holm-Bonferroni correction across K levels.
    adj_rand = holm_bonferroni(raw_p_vs_rand)
    adj_orth = holm_bonferroni(raw_p_vs_orth)
    for row, pr, po in zip(topk_results, adj_rand, adj_orth):
        row["stat_rand_minus_native"]["p_adj_holm"] = pr
        row["stat_orth_minus_native"]["p_adj_holm"] = po
    for row, pc in zip(topk_results, holm_bonferroni(raw_p_vs_comp)):
        row["stat_comp_minus_native"]["p_adj_holm"] = pc
    if raw_p_vs_pca:
        adj_pca = holm_bonferroni(raw_p_vs_pca)
        for idx_r, pp in zip(pca_row_indices, adj_pca):
            topk_results[idx_r]["stat_pca_minus_native"]["p_adj_holm"] = pp

    # 2. Central percentile-band mean-ablation sweep (Goodfire Table 1).
    q_levels = disc_stats[layers[0]]["quantile_levels"].tolist()
    q_idx = {round(q, 3): i for i, q in enumerate(q_levels)}
    band_specs = [(0.25, 0.75), (0.10, 0.90), (0.05, 0.95), (0.03, 0.97), (0.01, 0.99)]
    band_results: List[Dict[str, Any]] = []
    intact_mean = max(intact["nmse_ci"]["mean"], 1e-12)
    for lo_q, hi_q in band_specs:
        if round(lo_q, 3) not in q_idx or round(hi_q, 3) not in q_idx:
            continue
        i_lo, i_hi = q_idx[round(lo_q, 3)], q_idx[round(hi_q, 3)]

        def _band_setup(hm: GPhyTNeuronHookManager, _ilo=i_lo, _ihi=i_hi):
            for l in layers:
                q_mat = disc_stats[l]["quantiles"]
                base = disc_stats[l]["mean"] if use_mean_baseline else None
                hm.intervene_percentile_band(l, q_mat[_ilo], q_mat[_ihi], baseline=base)

        res_band = evaluate_model_on_windows(model, test_windows, device, dtype, _band_setup, rollout_steps=rollout_steps)
        band_results.append(
            {
                "band": f"p{int(lo_q*100)}-p{int(hi_q*100)}",
                "ablated_pct_nominal": round((hi_q - lo_q) * 100.0, 1),
                "nmse": res_band["nmse_ci"],
                "nmse_ratio": float(res_band["nmse_ci"]["mean"] / intact_mean),
            }
        )

    # Rotation round-trip floor (audit 2026-12-06; fixed 2026-12-07 to really rotate, see rotation_roundtrip_floor).
    floor = rotation_roundtrip_floor(model, test_windows, layers, {l: disc_stats[l]["mean"] for l in layers} if use_mean_baseline else None,
                                     intact, device, dtype, rollout_steps)

    return {
        "d_mlp": d_mlp,
        "layers": list(layers),
        "rollout_steps": rollout_steps,
        "use_mean_baseline": use_mean_baseline,
        "n_pca_tokens": n_pca_tokens,
        "intact": intact,
        "topk_sweep": topk_results,
        "percentile_bands": band_results,
        "rotation_roundtrip_floor": floor,
    }


def rotation_roundtrip_floor(
    model: nn.Module,
    test_windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    baselines: Optional[Dict[int, torch.Tensor]],
    intact: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    rollout_steps: int = 1,
) -> Dict[str, float]:
    """NMSE ratio of a K = 100 % rotated-basis round trip (identity and one Haar Q) in every layer vs the intact model.

    Global context:
        Every rotated-basis condition (Orth-Q, PCA) computes `baseline + ((a - baseline) Q)_topK Q^T` in the model's
        dtype (bf16 for GPhyT-XL). At K = 100 % this is the identity map up to rounding, so the ratio measures how much
        of a rotated-basis NMSE ratio is arithmetic error rather than sparsification. `force_roundtrip=True` is
        required: without it the hook returns its input at K = d_mlp and the floor is 1 by construction.
    Local explanation:
        Identity basis: isolates the centring / un-centring rounding. Haar Q (seed 101 + 31 l, as Orth-Q seed 1):
        adds the two d_mlp x d_mlp matmuls.
    """
    d_mlp = model.attention_blocks[layers[0]].mlp.mlp[0].out_features
    intact_mean = float(intact["nmse_ci"]["mean"])
    intact_ch = max(float(np.mean(intact["traj_nmse_per_channel"])), 1e-12)
    floor: Dict[str, float] = {}
    for name, q_fn in (("identity", lambda l: torch.eye(d_mlp, device=device, dtype=dtype)),
                       ("orth_q_seed101", lambda l: random_orthogonal_matrix(d_mlp, seed=101 + 31 * l, device=device, dtype=dtype))):
        q_full = {l: q_fn(l) for l in layers}

        def _floor_setup(hm: GPhyTNeuronHookManager, _qs=q_full):
            for l in layers:
                hm.intervene_rotated_topk(l, d_mlp, basis_q=_qs[l], baseline=None if baselines is None else baselines[l], force_roundtrip=True)

        res_f = evaluate_model_on_windows(model, test_windows, device, dtype, _floor_setup, rollout_steps=rollout_steps)
        floor[f"{name}_k100_ratio"] = float(res_f["nmse_ci"]["mean"] / intact_mean)
        floor[f"{name}_k100_ratio_per_channel"] = float(np.mean(res_f["traj_nmse_per_channel"]) / intact_ch)
        floor[f"{name}_k100_max_traj_rel_diff"] = float(np.max(np.abs(np.asarray(res_f["traj_nmse"]) / np.maximum(intact["traj_nmse"], 1e-12) - 1.0)))
        del q_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return floor


def run_cayley_rotational_recovery(
    activations: torch.Tensor,
    subspace_dim: int = 128,
    steps: int = 400,
    lr: float = 0.05,
    seeds: Sequence[int] = (0, 1, 2),
    n_null: int = 1000,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Optimize an orthogonal rotation `R = Q_init @ exp(A) in SO(d)` to maximize activation kurtosis.

    Global context:
        Implements Cammarata's rotational-recovery test (`already-clean.goodfire.com`)
        via Lie-algebra matrix-exponential parameterization `R = Q_init @ exp(A)`
        with skew-symmetric generator `A = 0.5 * (M - M^T)` and `det(Q_init) = +1`
        so `R` remains strictly in `SO(d)`. (Retains function name
        `run_cayley_rotational_recovery` with alias `run_lie_rotational_recovery`
        for backward import compatibility.) Compares Hungarian-matched axis
        cosine similarity against `n_null` (default 1,000) Haar-random orthogonal
        draws (Mezzadri, 2007, arXiv:math-ph/0609050) so the preregistered
        `p < 0.001` threshold is statistically achievable.
    """
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    x_full = activations.float()
    d_total = x_full.shape[-1]
    d = min(d_total, subspace_dim)

    # Select top-variance native neurons so the subspace contains active signal.
    stds = x_full.std(dim=0)
    top_idx = torch.topk(stds, k=d).indices.sort().values
    x = x_full[:, top_idx]
    x = x - x.mean(dim=0, keepdim=True)
    # Normalize each axis to unit RMS so kurtosis optimization cannot cheat by scaling variance.
    x = x / (x.pow(2).mean(dim=0, keepdim=True).sqrt() + 1e-6)
    x = x.to(dev)

    # Vectorized Haar-random orthogonal null distribution (Mezzadri, 2007, Eq. 5) in chunks.
    null_scores: List[float] = []
    gen_null = torch.Generator(device="cpu").manual_seed(9000)
    chunk_sz = 100
    for start in range(0, n_null, chunk_sz):
        bs = min(chunk_sz, n_null - start)
        g = torch.randn((bs, d, d), generator=gen_null, dtype=torch.float32)
        q_b, r_b = torch.linalg.qr(g)
        diag = torch.diagonal(r_b, dim1=-2, dim2=-1)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        q_b = (q_b * signs.unsqueeze(-2)).numpy()
        for bi in range(bs):
            q_rand = q_b[bi]
            r_ind, c_ind = linear_sum_assignment(-np.abs(q_rand))
            null_scores.append(float(np.abs(q_rand[r_ind, c_ind]).mean()))

    seed_runs: List[Dict[str, Any]] = []
    for s in seeds:
        q_init = random_orthogonal_matrix(d, seed=500 + s, device=dev)
        # Project `q_init` onto `SO(d)` (`det = +1`) so `Q_init @ exp(skew)` stays strictly in `SO(d)`.
        if float(torch.linalg.det(q_init).item()) < 0.0:
            q_init = q_init.clone()
            q_init[:, 0] = -q_init[:, 0]
        # Parameterize `R = Q_init @ exp(A)` with skew-symmetric `A = 0.5 * (M - M^T)`.
        m_param = nn.Parameter(torch.zeros((d, d), device=dev, dtype=torch.float32))
        opt = torch.optim.Adam([m_param], lr=lr)

        init_kurt = float(_l4_concentration(x @ q_init).item())
        for _ in range(steps):
            opt.zero_grad()
            skew = 0.5 * (m_param - m_param.T)
            r_mat = q_init @ torch.matrix_exp(skew)
            u = x @ r_mat
            # Maximize L4/L2^2 kurtosis -> minimize negative L4 concentration.
            loss = -_l4_concentration(u)
            loss.backward()
            opt.step()

        with torch.no_grad():
            skew = 0.5 * (m_param - m_param.T)
            r_final = (q_init @ torch.matrix_exp(skew)).cpu().numpy()
            final_kurt = float(_l4_concentration(x @ torch.from_numpy(r_final).to(dev)).item())
            native_kurt = float(_l4_concentration(x).item())
            # Measure alignment of columns of `r_final` to native standard basis via Hungarian matching.
            r_ind, c_ind = linear_sum_assignment(-np.abs(r_final))
            matched_cos = np.abs(r_final[r_ind, c_ind])
            orth_err = float(np.max(np.abs(r_final.T @ r_final - np.eye(d))))
            seed_runs.append(
                {
                    "seed": int(s),
                    "init_kurtosis": init_kurt,
                    "final_kurtosis": final_kurt,
                    "native_kurtosis": native_kurt,
                    "mean_hungarian_cos": float(matched_cos.mean()),
                    "frac_aligned_gt_08": float((matched_cos > 0.8).mean()),
                    "frac_aligned_gt_095": float((matched_cos > 0.95).mean()),
                    "orthogonality_max_err": orth_err,
                }
            )

    mean_recovered = float(np.mean([r["mean_hungarian_cos"] for r in seed_runs]))
    null_mean = float(np.mean(null_scores))
    null_std = float(np.std(null_scores, ddof=1))
    p_val = float((1 + sum(1 for v in null_scores if v >= mean_recovered)) / (len(null_scores) + 1))

    return {
        "parameterization": "lie_matrix_exp_SO_d",
        "subspace_dim": int(d),
        "d_total": int(d_total),
        "n_null": int(n_null),
        "seed_runs": seed_runs,
        "mean_hungarian_cos": mean_recovered,
        "null_mean_cos": null_mean,
        "null_std_cos": null_std,
        "p_value_vs_null": p_val,
    }


# Explicit descriptive alias matching the actual Lie-algebra matrix-exponential implementation.
run_lie_rotational_recovery = run_cayley_rotational_recovery


def _l4_concentration(u: torch.Tensor) -> torch.Tensor:
    """Normalized L4 kurtosis objective averaged across coordinates: mean_j [E[u_j^4] / (E[u_j^2]^2 + eps)]."""
    m2 = u.pow(2).mean(dim=0)
    m4 = u.pow(4).mean(dim=0)
    return (m4 / (m2.pow(2) + 1e-8)).mean()
