"""
Pillar 2A: Full-model native neuron census, observable selectivity, and Direct Field Lens.

Global context:
    Profiles every MLP neuron across layers (up to 163,840 neurons in `gphyt-XL`)
    on Discovery and Held-Out Test physics trajectories:
      1. Streaming activation moments (mean, std, skewness, excess kurtosis,
         positive firing rate, negative GELU-trough rate, quantiles).
      2. Patch-level physical observable selectivity (correlations against all
         25 exact PDE observables + tail purity at >p95 / >p99) directly
         compared against matched Haar-random orthogonal directions.
      3. Direct Field Lens: linear projection of each neuron's write vector
         `W_down[:, n]` through GPhyT's `LinearDetokenizer` into a concrete
         `(16, 16, 5)` physical derivative template.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

from gphyt_interp.config import CHANNEL_NAMES
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, random_orthogonal_matrix, temporary_hooks
from gphyt_interp.observables import OBSERVABLE_NAMES, compute_patch_observables
from gphyt_interp.stats import paired_bootstrap_ci, paired_wilcoxon_and_effect


@torch.inference_mode()
def compute_direct_field_lens(model: nn.Module, layer: int) -> torch.Tensor:
    """Project every neuron write column `W_down[:, n]` in `layer` through GPhyT's linear detokenizer.

    Local explanation:
        In GPhyT (`tokenizer.py`), `LinearDetokenizer` maps a single token vector
        of shape `(1, 1, 1, 1, d_model)` linearly via a transposed conv / linear
        layer into `(1, 1, 16, 16, 5)` physical field derivatives. Applying the
        detokenizer's linear weight (zeroing its bias so we isolate the pure
        neuron write direction) yields each neuron's exact `(d_mlp, 16, 16, 5)`
        physical derivative stamp.
    """
    _, _, _, down_lin = get_mlp_modules(model, layer)
    # `down_lin.weight` has shape `(d_model, d_mlp)` -> columns are neuron write vectors.
    w_down = down_lin.weight.detach().float().T  # (d_mlp, d_model)
    d_mlp, d_model = w_down.shape

    # LinearDetokenizer applies `ConvTranspose3d` or `Linear` to reshape token -> (1, 16, 16, 5).
    # Construct unit batch of `(d_mlp, 1, 1, 1, d_model)` and subtract zero-vector bias output.
    device = down_lin.weight.device
    dtype = down_lin.weight.dtype
    zero_tok = torch.zeros((1, 1, 1, 1, d_model), device=device, dtype=dtype)
    bias_stamp = model.detokenizer(zero_tok).float()  # (1, 1, 16, 16, 5)

    # Chunk to keep peak memory small for d_mlp=5120.
    stamps: List[torch.Tensor] = []
    chunk = 256
    for start in range(0, d_mlp, chunk):
        end = min(d_mlp, start + chunk)
        tok_batch = w_down[start:end].to(device=device, dtype=dtype).view(end - start, 1, 1, 1, d_model)
        out = model.detokenizer(tok_batch).float() - bias_stamp  # (chunk, 1, 16, 16, 5)
        stamps.append(out[:, 0].cpu())
    return torch.cat(stamps, dim=0)  # (d_mlp, 16, 16, 5)


def summarize_field_lens_kernels(stamps: torch.Tensor) -> Dict[str, np.ndarray]:
    """Summarize each neuron's `(16, 16, 5)` Direct Field Lens stamp by channel dominance & spatial gradient."""
    # Energy per physical channel: (d_mlp, 5)
    ch_energy = stamps.pow(2).mean(dim=(1, 2)).numpy()
    total_energy = ch_energy.sum(axis=1, keepdims=True) + 1e-12
    ch_frac = ch_energy / total_energy
    dom_channel = np.argmax(ch_frac, axis=1)
    dom_frac = np.max(ch_frac, axis=1)
    # Spatial smoothness vs sharpness ratio (mean gradient energy / total energy).
    dy = (stamps[:, 1:, :, :] - stamps[:, :-1, :, :]).pow(2).mean(dim=(1, 2, 3)).numpy()
    dx = (stamps[:, :, 1:, :] - stamps[:, :, :-1, :]).pow(2).mean(dim=(1, 2, 3)).numpy()
    spatial_roughness = (dx + dy) / (stamps.pow(2).mean(dim=(1, 2, 3)).numpy() + 1e-12)
    return {
        "channel_energy_frac": ch_frac.astype(np.float32),
        "dominant_channel": dom_channel.astype(np.int32),
        "dominant_channel_frac": dom_frac.astype(np.float32),
        "spatial_roughness": spatial_roughness.astype(np.float32),
        "l2_norm": np.sqrt(total_energy[:, 0]).astype(np.float32),
    }


@torch.inference_mode()
def run_neuron_census(
    model: nn.Module,
    windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    patch_size: Tuple[int, int, int] = (1, 16, 16),
    random_dir_seed: int = 1337,
    max_spearman_tokens: int = 1536,
) -> Dict[str, Any]:
    """Run full-layer streaming census of native neurons vs. matched random orthogonal directions.

    Global context:
        Computes exact streaming Pearson correlations AND preregistered (H3a)
        tie-aware Spearman rank correlations `|rho|` between every neuron (and
        every matched Haar-random orthogonal direction in the same layer) and
        all 25 physical observables, plus higher-order activation moments,
        tail regime purity (`>p95` and `>p99`), and Direct Field Lens summaries.
    """
    n_obs = len(OBSERVABLE_NAMES)
    d_mlp = model.attention_blocks[layers[0]].mlp.mlp[0].out_features

    # Precompute one random orthogonal basis per layer on CPU for matched direction comparison.
    # For large d_mlp (e.g. 5120), comparing 512 random unit directions per layer keeps census
    # fast while remaining statistically over-powered for paired/unpaired tests.
    n_rand_dirs = min(d_mlp, 512)
    rand_proj: Dict[int, torch.Tensor] = {}
    for l in layers:
        q = random_orthogonal_matrix(d_mlp, seed=random_dir_seed + 17 * l, device=torch.device("cpu"))
        rand_proj[l] = q[:, :n_rand_dirs].contiguous()  # (d_mlp, n_rand_dirs)

    # Online accumulators in float64 for exact zero-drift correlation & moment computation.
    obs_sum = torch.zeros(n_obs, dtype=torch.float64)
    obs_sq = torch.zeros(n_obs, dtype=torch.float64)
    n_tokens = 0

    def _init_acc(dim: int) -> Dict[str, torch.Tensor]:
        return {
            "m1": torch.zeros(dim, dtype=torch.float64),
            "m2": torch.zeros(dim, dtype=torch.float64),
            "m3": torch.zeros(dim, dtype=torch.float64),
            "m4": torch.zeros(dim, dtype=torch.float64),
            "pos_cnt": torch.zeros(dim, dtype=torch.float64),
            "neg_dip_cnt": torch.zeros(dim, dtype=torch.float64),
            "cross_obs": torch.zeros((dim, n_obs), dtype=torch.float64),
        }

    native_acc = {l: _init_acc(d_mlp) for l in layers}
    rand_acc = {l: _init_acc(n_rand_dirs) for l in layers}

    # Stratified token subsampling for exact preregistered Spearman |rho| & >p95/>p99 tail purity.
    est_total_tokens = max(1, len(windows) * 512)
    spearman_stride = max(1, est_total_tokens // max(1, max_spearman_tokens))
    obs_samples: List[np.ndarray] = []
    ds_samples: List[np.ndarray] = []
    nat_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rnd_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    # Dataset-level firing rates (regime selectivity across physics domains).
    dataset_names = sorted({w.dataset_name for w in windows})
    ds_to_idx = {name: i for i, name in enumerate(dataset_names)}
    ds_sum_native = {l: torch.zeros((len(dataset_names), d_mlp), dtype=torch.float64) for l in layers}
    ds_tok_counts = torch.zeros(len(dataset_names), dtype=torch.float64)

    for win in windows:
        x = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        # Patch-level physical observables: (1, T_p, H_p, W_p, 25) -> (N_tok, 25)
        patch_obs = compute_patch_observables(win.x.unsqueeze(0), patch_size=patch_size).reshape(-1, n_obs).to(torch.float64)
        obs_sum += patch_obs.sum(dim=0)
        obs_sq += patch_obs.pow(2).sum(dim=0)
        nt = patch_obs.shape[0]
        n_tokens += nt
        ds_i = ds_to_idx[win.dataset_name]
        ds_tok_counts[ds_i] += nt

        sub_obs = patch_obs[::spearman_stride].numpy().astype(np.float32)
        obs_samples.append(sub_obs)
        ds_samples.append(np.full(sub_obs.shape[0], ds_i, dtype=np.int32))

        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=layers, store_pre_gelu=False, to_cpu=True)
            _ = model(x)

        for l in layers:
            a = cache["post"][l].reshape(-1, d_mlp).to(torch.float64)
            acc = native_acc[l]
            acc["m1"] += a.sum(dim=0)
            a2 = a.pow(2)
            acc["m2"] += a2.sum(dim=0)
            acc["m3"] += (a2 * a).sum(dim=0)
            acc["m4"] += a2.pow(2).sum(dim=0)
            acc["pos_cnt"] += (a > 0.05).to(torch.float64).sum(dim=0)
            acc["neg_dip_cnt"] += (a < -0.02).to(torch.float64).sum(dim=0)
            acc["cross_obs"] += a.T @ patch_obs
            ds_sum_native[l][ds_i] += a.abs().sum(dim=0)

            # Random orthogonal direction projections (same layer activation manifold).
            a32 = a.to(torch.float32)
            r = a32 @ rand_proj[l]
            r64 = r.to(torch.float64)
            racc = rand_acc[l]
            racc["m1"] += r64.sum(dim=0)
            r2 = r64.pow(2)
            racc["m2"] += r2.sum(dim=0)
            racc["m3"] += (r2 * r64).sum(dim=0)
            racc["m4"] += r2.pow(2).sum(dim=0)
            racc["pos_cnt"] += (r64 > 0.05).to(torch.float64).sum(dim=0)
            racc["neg_dip_cnt"] += (r64 < -0.02).to(torch.float64).sum(dim=0)
            racc["cross_obs"] += r64.T @ patch_obs

            nat_samples[l].append(a32[::spearman_stride].numpy())
            rnd_samples[l].append(r[::spearman_stride].numpy())

    obs_mean = obs_sum / max(n_tokens, 1)
    obs_std = torch.sqrt((obs_sq / max(n_tokens, 1) - obs_mean.pow(2)).clamp_min(1e-12))

    # Precompute rank-standardized observables once for fast exact Spearman |rho|.
    obs_s_mat = np.concatenate(obs_samples, axis=0)[:max_spearman_tokens]
    ds_s_arr = np.concatenate(ds_samples, axis=0)[:max_spearman_tokens]
    n_sp = obs_s_mat.shape[0]
    obs_ranks = rankdata(obs_s_mat, axis=0).astype(np.float64)
    obs_r_mu = obs_ranks.mean(axis=0, keepdims=True)
    obs_r_sd = obs_ranks.std(axis=0, keepdims=True)
    obs_r_valid = obs_r_sd[0] > 1e-9
    obs_r_z = np.zeros_like(obs_ranks)
    obs_r_z[:, obs_r_valid] = (obs_ranks[:, obs_r_valid] - obs_r_mu[:, obs_r_valid]) / obs_r_sd[:, obs_r_valid]

    def _spearman_and_tail_purity(mat: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Compute exact tie-aware max |Spearman rho| per unit and mean >p95 / >p99 regime purity."""
        ranks = rankdata(mat, axis=0).astype(np.float64)
        mu_r = ranks.mean(axis=0, keepdims=True)
        sd_r = ranks.std(axis=0, keepdims=True)
        valid_u = sd_r[0] > 1e-9
        rz = np.zeros_like(ranks)
        rz[:, valid_u] = (ranks[:, valid_u] - mu_r[:, valid_u]) / sd_r[:, valid_u]
        rho_mat = np.abs((rz.T @ obs_r_z) / max(n_sp, 1))
        max_rho = np.clip(rho_mat.max(axis=1), 0.0, 1.0).astype(np.float32)

        # Preregistered tail regime purity at >p95 and >p99 (dominant dataset share in upper tail).
        n_ds = max(1, len(dataset_names))
        if n_ds <= 1:
            return max_rho, 1.0, 1.0
        q95 = np.quantile(mat, 0.95, axis=0)
        q99 = np.quantile(mat, 0.99, axis=0)
        mask95 = mat >= q95[None, :]
        mask99 = mat >= q99[None, :]
        cnt95 = np.maximum(mask95.sum(axis=0), 1)
        cnt99 = np.maximum(mask99.sum(axis=0), 1)
        p95_max = np.zeros(mat.shape[1], dtype=np.float64)
        p99_max = np.zeros(mat.shape[1], dtype=np.float64)
        for di in range(n_ds):
            in_d = ds_s_arr == di
            p95_max = np.maximum(p95_max, mask95[in_d].sum(axis=0) / cnt95)
            p99_max = np.maximum(p99_max, mask99[in_d].sum(axis=0) / cnt99)
        return max_rho, float(p95_max.mean()), float(p99_max.mean())

    def _finalize(acc: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        mu = acc["m1"] / max(n_tokens, 1)
        ex2 = acc["m2"] / max(n_tokens, 1)
        ex3 = acc["m3"] / max(n_tokens, 1)
        ex4 = acc["m4"] / max(n_tokens, 1)
        var = (ex2 - mu.pow(2)).clamp_min(1e-12)
        std = torch.sqrt(var)
        # Central 3rd and 4th moments via binomial expansion.
        mu3 = ex3 - 3.0 * mu * ex2 + 2.0 * mu.pow(3)
        mu4 = ex4 - 4.0 * mu * ex3 + 6.0 * mu.pow(2) * ex2 - 3.0 * mu.pow(4)
        skew = mu3 / (std.pow(3) + 1e-12)
        excess_kurt = mu4 / (var.pow(2) + 1e-12) - 3.0

        cov = acc["cross_obs"] / max(n_tokens, 1) - torch.outer(mu, obs_mean)
        corr = cov / (torch.outer(std, obs_std) + 1e-12)
        corr = corr.clamp(-1.0, 1.0)
        abs_corr = corr.abs()
        max_abs_corr, best_obs_idx = abs_corr.max(dim=1)
        return {
            "mean": mu.numpy().astype(np.float32),
            "std": std.numpy().astype(np.float32),
            "skewness": skew.numpy().astype(np.float32),
            "excess_kurtosis": excess_kurt.numpy().astype(np.float32),
            "pos_active_rate": (acc["pos_cnt"] / max(n_tokens, 1)).numpy().astype(np.float32),
            "neg_dip_rate": (acc["neg_dip_cnt"] / max(n_tokens, 1)).numpy().astype(np.float32),
            "corr_matrix": corr.numpy().astype(np.float32),
            "max_abs_corr": max_abs_corr.numpy().astype(np.float32),
            "best_obs_idx": best_obs_idx.numpy().astype(np.int32),
        }

    layer_summaries: List[Dict[str, Any]] = []
    arrays_out: Dict[str, np.ndarray] = {}

    for l in layers:
        nat = _finalize(native_acc[l])
        rnd = _finalize(rand_acc[l])
        nat_sp_mat = np.concatenate(nat_samples[l], axis=0)[:n_sp]
        rnd_sp_mat = np.concatenate(rnd_samples[l], axis=0)[:n_sp]
        nat_max_rho, nat_p95_pur, nat_p99_pur = _spearman_and_tail_purity(nat_sp_mat)
        rnd_max_rho, rnd_p95_pur, rnd_p99_pur = _spearman_and_tail_purity(rnd_sp_mat)
        # Release sample buffers per layer immediately to minimize peak RAM.
        nat_samples[l].clear()
        rnd_samples[l].clear()

        stamps = compute_direct_field_lens(model, l)
        lens_summary = summarize_field_lens_kernels(stamps)

        # Regime selectivity (max dataset share of mean |a| across datasets).
        ds_means = ds_sum_native[l] / ds_tok_counts.clamp_min(1.0).unsqueeze(1)
        ds_shares = ds_means / (ds_means.sum(dim=0, keepdim=True) + 1e-12)
        regime_spec = ds_shares.max(dim=0).values.numpy().astype(np.float32)

        # Compare native vs random kurtosis, Pearson |r|, Spearman |rho|, & tail regime purity.
        layer_summaries.append(
            {
                "layer": int(l),
                "native_kurtosis_median": float(np.median(nat["excess_kurtosis"])),
                "random_kurtosis_median": float(np.median(rnd["excess_kurtosis"])),
                "native_kurtosis_mean": float(np.mean(nat["excess_kurtosis"])),
                "random_kurtosis_mean": float(np.mean(rnd["excess_kurtosis"])),
                "native_max_abs_corr_mean": float(np.mean(nat["max_abs_corr"])),
                "random_max_abs_corr_mean": float(np.mean(rnd["max_abs_corr"])),
                "native_max_abs_corr_p90": float(np.quantile(nat["max_abs_corr"], 0.90)),
                "random_max_abs_corr_p90": float(np.quantile(rnd["max_abs_corr"], 0.90)),
                "native_max_abs_spearman_mean": float(np.mean(nat_max_rho)),
                "random_max_abs_spearman_mean": float(np.mean(rnd_max_rho)),
                "native_max_abs_spearman_p90": float(np.quantile(nat_max_rho, 0.90)),
                "random_max_abs_spearman_p90": float(np.quantile(rnd_max_rho, 0.90)),
                "native_tail_purity_p95": nat_p95_pur,
                "random_tail_purity_p95": rnd_p95_pur,
                "native_tail_purity_p99": nat_p99_pur,
                "random_tail_purity_p99": rnd_p99_pur,
                "native_pos_active_rate_mean": float(np.mean(nat["pos_active_rate"])),
                "native_neg_dip_rate_mean": float(np.mean(nat["neg_dip_rate"])),
                "regime_specificity_mean": float(np.mean(regime_spec)),
                "field_lens_dom_channel_frac_mean": float(np.mean(lens_summary["dominant_channel_frac"])),
                "field_lens_dom_channel_counts": {
                    CHANNEL_NAMES[c]: int((lens_summary["dominant_channel"] == c).sum()) for c in range(5)
                },
            }
        )

        arrays_out[f"L{l}_native_mean"] = nat["mean"]
        arrays_out[f"L{l}_native_std"] = nat["std"]
        arrays_out[f"L{l}_native_kurtosis"] = nat["excess_kurtosis"]
        arrays_out[f"L{l}_native_max_abs_corr"] = nat["max_abs_corr"]
        arrays_out[f"L{l}_native_max_abs_spearman"] = nat_max_rho
        arrays_out[f"L{l}_native_best_obs_idx"] = nat["best_obs_idx"]
        arrays_out[f"L{l}_native_corr_matrix"] = nat["corr_matrix"]
        arrays_out[f"L{l}_random_kurtosis"] = rnd["excess_kurtosis"]
        arrays_out[f"L{l}_random_max_abs_corr"] = rnd["max_abs_corr"]
        arrays_out[f"L{l}_random_max_abs_spearman"] = rnd_max_rho
        arrays_out[f"L{l}_regime_spec"] = regime_spec
        arrays_out[f"L{l}_lens_dom_ch"] = lens_summary["dominant_channel"]
        arrays_out[f"L{l}_lens_dom_frac"] = lens_summary["dominant_channel_frac"]
        arrays_out[f"L{l}_lens_ch_energy_frac"] = lens_summary["channel_energy_frac"]

    # Layer-paired statistical summary across all analyzed layers (native vs random).
    nat_corrs = [s["native_max_abs_corr_mean"] for s in layer_summaries]
    rnd_corrs = [s["random_max_abs_corr_mean"] for s in layer_summaries]
    nat_rhos = [s["native_max_abs_spearman_mean"] for s in layer_summaries]
    rnd_rhos = [s["random_max_abs_spearman_mean"] for s in layer_summaries]
    nat_kurts = [s["native_kurtosis_median"] for s in layer_summaries]
    rnd_kurts = [s["random_kurtosis_median"] for s in layer_summaries]
    nat_p95 = [s["native_tail_purity_p95"] for s in layer_summaries]
    rnd_p95 = [s["random_tail_purity_p95"] for s in layer_summaries]
    nat_p99 = [s["native_tail_purity_p99"] for s in layer_summaries]
    rnd_p99 = [s["random_tail_purity_p99"] for s in layer_summaries]

    return {
        "n_tokens": int(n_tokens),
        "n_spearman_tokens": int(n_sp),
        "d_mlp": int(d_mlp),
        "n_random_dirs_per_layer": int(n_rand_dirs),
        "observable_names": list(OBSERVABLE_NAMES),
        "dataset_names": dataset_names,
        "layer_summaries": layer_summaries,
        "overall_selectivity_stat": paired_wilcoxon_and_effect(nat_corrs, rnd_corrs, alternative="greater"),
        "overall_spearman_stat": paired_wilcoxon_and_effect(nat_rhos, rnd_rhos, alternative="greater"),
        "overall_kurtosis_stat": paired_wilcoxon_and_effect(nat_kurts, rnd_kurts, alternative="greater"),
        "overall_tail_purity_p95_stat": paired_wilcoxon_and_effect(nat_p95, rnd_p95, alternative="greater"),
        "overall_tail_purity_p99_stat": paired_wilcoxon_and_effect(nat_p99, rnd_p99, alternative="greater"),
        "overall_native_corr_ci": paired_bootstrap_ci(nat_corrs),
        "overall_random_corr_ci": paired_bootstrap_ci(rnd_corrs),
        "overall_native_spearman_ci": paired_bootstrap_ci(nat_rhos),
        "overall_random_spearman_ci": paired_bootstrap_ci(rnd_rhos),
        "arrays": arrays_out,
    }
