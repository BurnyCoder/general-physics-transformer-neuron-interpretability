"""
Pillar 2C: Held-out physical-rule Detection AUROC and Causal Ablation-Damage Recovery.

Global context:
    Adapts Goodfire's Section 4 evaluation (`Evaluating Neuron Descriptions`,
    Tigges et al., 2026) to continuum physics: fits a compact, interpretable
    sparse physical rule (top-2 physical observables + positive-part threshold,
    strictly fitted on Discovery trajectories) for each native neuron and each
    matched random orthogonal direction, then evaluates on Held-Out Test:
      1. Detection AUROC: distinguishing strong firings (>p95) from matched
         same-dataset non-firings (<p50) using ONLY the rule score.
      2. Causal Ablation-Damage Recovery Score: replacing the real neuron's
         activation in the live GPhyT forward pass with the rule-predicted
         activation and measuring what fraction of mean-ablation MSE damage is
         recovered.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import random_orthogonal_matrix, temporary_hooks
from gphyt_interp.observables import OBSERVABLE_NAMES, compute_patch_observables, compute_physics_losses
from gphyt_interp.stats import (
    bootstrap_median_ci,
    paired_bootstrap_ci,
    unpaired_mannwhitney_and_effect,
)


def fit_sparse_physics_rule(
    obs_disc: np.ndarray,
    act_disc: np.ndarray,
    top_k_features: int = 2,
) -> Dict[str, Any]:
    """Fit a compact interpretable 2-observable linear-GELU rule strictly on Discovery tokens.

    Local explanation:
        Standardizes each observable using Discovery mean/std, selects the
        `top_k_features` observables with highest absolute Pearson correlation
        to `act_disc`, fits ordinary least squares on those 2 observables, and
        applies a GELU-compatible soft floor (`max(pred, min_disc)`) so every
        rule has an explicit concise physical formula like:
        `a_hat = clip(c0 + c1 * vorticity_z + c2 * shear_strain_z)`.
    """
    mu_o = obs_disc.mean(axis=0)
    sd_o = obs_disc.std(axis=0) + 1e-8
    z_o = (obs_disc - mu_o) / sd_o

    a_c = act_disc - act_disc.mean()
    a_sd = act_disc.std() + 1e-8
    corrs = (z_o.T @ a_c) / (len(act_disc) * a_sd)
    top_idx = np.argsort(np.abs(corrs))[-top_k_features:][::-1]

    design = np.column_stack([np.ones(len(act_disc)), z_o[:, top_idx]])
    coeffs, _, _, _ = np.linalg.lstsq(design, act_disc, rcond=None)
    p95 = float(np.quantile(act_disc, 0.95))
    p50 = float(np.quantile(act_disc, 0.50))
    return {
        "feature_indices": [int(i) for i in top_idx],
        "feature_names": [OBSERVABLE_NAMES[int(i)] for i in top_idx],
        "obs_mean": mu_o[top_idx].tolist(),
        "obs_std": sd_o[top_idx].tolist(),
        "coeffs": coeffs.tolist(),
        "disc_mean": float(act_disc.mean()),
        "disc_min": float(act_disc.min()),
        "disc_p50": p50,
        "disc_p95": p95,
    }


def predict_sparse_physics_rule(rule: Dict[str, Any], obs_eval: np.ndarray) -> np.ndarray:
    """Apply a Discovery-fitted sparse physical rule to held-out patch observables."""
    idx = rule["feature_indices"]
    mu = np.asarray(rule["obs_mean"], dtype=np.float64)
    sd = np.asarray(rule["obs_std"], dtype=np.float64)
    coeffs = np.asarray(rule["coeffs"], dtype=np.float64)
    z = (obs_eval[:, idx] - mu) / sd
    pred = coeffs[0] + z @ coeffs[1:]
    return np.maximum(pred, rule["disc_min"])


@torch.inference_mode()
def evaluate_rules_detection_and_recovery(
    model: nn.Module,
    discovery_windows: Sequence[TrajectoryWindow],
    test_windows: Sequence[TrajectoryWindow],
    layer: int,
    neuron_indices: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    patch_size: Tuple[int, int, int] = (1, 16, 16),
    seed: int = 42,
    unit_groups: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate held-out Detection AUROC & Causal Ablation-Damage Recovery vs. random directions.

    Global context:
        Compares independently sampled native neurons and Haar-random orthogonal
        directions using unpaired Mann-Whitney U tests, reporting BOTH medians
        (preregistered H5 primary estimator) and means with 95% bootstrap CIs,
        explicit non-positive ablation-damage rates, positive-damage-only
        recovery, and unbiased random-subset breakdowns when `unit_groups` is given.
    """
    d_mlp = model.attention_blocks[layer].mlp.mlp[0].out_features
    n_units = len(neuron_indices)
    groups = list(unit_groups) if unit_groups is not None else ["native"] * n_units
    q_rand = random_orthogonal_matrix(d_mlp, seed=seed + 313 * layer, device=torch.device("cpu"))[:, :n_units]

    def _harvest(wins: Sequence[TrajectoryWindow]):
        obs_list, nat_list, rnd_list, ds_list = [], [], [], []
        for w in wins:
            x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
            p_obs = compute_patch_observables(w.x.unsqueeze(0), patch_size=patch_size).reshape(-1, len(OBSERVABLE_NAMES)).numpy()
            with temporary_hooks(model) as hm:
                c = hm.record_mlp_activations(layers=[layer], to_cpu=True)
                _ = model(x)
            a_flat = c["post"][layer].reshape(-1, d_mlp).float()
            obs_list.append(p_obs)
            nat_list.append(a_flat[:, list(neuron_indices)].numpy())
            rnd_list.append((a_flat @ q_rand).numpy())
            ds_list.extend([w.dataset_name] * p_obs.shape[0])
        return (
            np.concatenate(obs_list, axis=0),
            np.concatenate(nat_list, axis=0),
            np.concatenate(rnd_list, axis=0),
            np.asarray(ds_list),
        )

    obs_disc, nat_disc, rnd_disc, _ = _harvest(discovery_windows)
    obs_test, nat_test, rnd_test, ds_test = _harvest(test_windows)

    # Precompute intact held-out MSE per test window for exact recovery denominator.
    intact_mses: List[float] = []
    test_patch_obs_per_win: List[np.ndarray] = []
    for w in test_windows:
        x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
        y_hat = model(x)
        loss = compute_physics_losses(y_hat, w.y[:1].unsqueeze(0).to(device=device), active_channels=w.active_channels)
        intact_mses.append(float(loss["mse"].item()))
        test_patch_obs_per_win.append(
            compute_patch_observables(w.x.unsqueeze(0), patch_size=patch_size).numpy()  # (1, T_p, H_p, W_p, 25)
        )
    intact_mse_mean = float(np.mean(intact_mses))

    def _eval_unit_group(disc_acts: np.ndarray, test_acts: np.ndarray, is_native: bool) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for u_i in range(n_units):
            rule = fit_sparse_physics_rule(obs_disc, disc_acts[:, u_i], top_k_features=2)
            pred_test = predict_sparse_physics_rule(rule, obs_test)

            # 1. Held-out Detection AUROC (firing > p95 vs strictly disjoint same-dataset non-firing <= p50).
            y_act = test_acts[:, u_i]
            if rule["disc_p95"] > rule["disc_p50"]:
                pos_mask = y_act >= rule["disc_p95"]
                neg_mask = y_act <= rule["disc_p50"]
            else:
                pos_mask = y_act > rule["disc_p95"]
                neg_mask = (y_act <= rule["disc_p50"]) & (~pos_mask)
            auroc_vals = []
            for ds_name in np.unique(ds_test):
                in_ds = ds_test == ds_name
                p_idx = np.where(pos_mask & in_ds)[0]
                n_idx = np.where(neg_mask & in_ds)[0]
                if len(p_idx) >= 3 and len(n_idx) >= 3:
                    y_bin = np.concatenate([np.ones(len(p_idx)), np.zeros(len(n_idx))])
                    y_scr = np.concatenate([pred_test[p_idx], pred_test[n_idx]])
                    auroc_vals.append(float(roc_auc_score(y_bin, y_scr)))
            # Fallback pooled if dataset-stratified counts are sparse.
            if not auroc_vals and pos_mask.sum() >= 2 and neg_mask.sum() >= 2:
                y_bin = np.concatenate([np.ones(pos_mask.sum()), np.zeros(neg_mask.sum())])
                y_scr = np.concatenate([pred_test[pos_mask], pred_test[neg_mask]])
                auroc_vals.append(float(roc_auc_score(y_bin, y_scr)))
            det_auroc = float(np.mean(auroc_vals)) if auroc_vals else 0.5

            # 2. Causal Ablation-Damage Recovery Score on live GPhyT forward pass.
            # Evaluate on windows where this unit has nontrivial firing (top 8 test windows).
            n_tok_w = test_patch_obs_per_win[0].shape[1] * test_patch_obs_per_win[0].shape[2] * test_patch_obs_per_win[0].shape[3]
            win_peaks = [float(np.max(np.abs(y_act[i * n_tok_w : (i + 1) * n_tok_w] - rule["disc_mean"]))) for i in range(len(test_windows))]
            eval_win_ids = np.argsort(win_peaks)[-min(8, len(test_windows)):]

            abl_mses, sim_mses, base_mses = [], [], []
            q_col = None if is_native else q_rand[:, u_i].to(device=device, dtype=dtype)
            n_idx_native = int(neuron_indices[u_i]) if is_native else -1

            for wi in eval_win_ids:
                w = test_windows[int(wi)]
                x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
                tgt = w.y[:1].unsqueeze(0).to(device=device)
                base_mses.append(intact_mses[int(wi)])

                # Mean-ablate the unit (native coordinate or rank-1 random orthogonal projection).
                def _ablate_fn(a: torch.Tensor) -> torch.Tensor:
                    out = a.clone()
                    if is_native:
                        out[..., n_idx_native] = rule["disc_mean"]
                    else:
                        proj = torch.einsum("...d,d->...", out, q_col)
                        out = out + (rule["disc_mean"] - proj).unsqueeze(-1) * q_col
                    return out

                with temporary_hooks(model) as hm:
                    hm.attach_post_gelu_hook(layer, _ablate_fn)
                    y_abl = model(x)
                abl_mses.append(float(compute_physics_losses(y_abl, tgt, active_channels=w.active_channels)["mse"].item()))

                # Replace real activation with rule-simulated activation!
                p_obs_grid = test_patch_obs_per_win[int(wi)]  # (1, T_p, H_p, W_p, 25)
                sim_flat = predict_sparse_physics_rule(rule, p_obs_grid.reshape(-1, len(OBSERVABLE_NAMES)))
                sim_grid = torch.from_numpy(sim_flat.reshape(p_obs_grid.shape[:-1])).to(device=device, dtype=dtype)

                def _sim_fn(a: torch.Tensor, _sg=sim_grid) -> torch.Tensor:
                    out = a.clone()
                    if is_native:
                        out[..., n_idx_native] = _sg
                    else:
                        proj = torch.einsum("...d,d->...", out, q_col)
                        out = out + (_sg - proj).unsqueeze(-1) * q_col
                    return out

                with temporary_hooks(model) as hm:
                    hm.attach_post_gelu_hook(layer, _sim_fn)
                    y_sim = model(x)
                sim_mses.append(float(compute_physics_losses(y_sim, tgt, active_channels=w.active_channels)["mse"].item()))

            ablation_damage = float(np.mean(abl_mses) - np.mean(base_mses))
            sim_damage = float(np.mean(sim_mses) - np.mean(base_mses))
            # Recovery = (L_ablate - L_sim) / (L_ablate - L_intact), clipped to [-1, 1.5] for stability.
            # Audit 2026-12-06: the legacy `simulation_recovery` zero-fills units whose ablation damage is
            # <= 1e-10 (it is NOT a measured recovery of 0). The raw, unclipped ratio (NaN when undefined) and
            # the damage relative to intact MSE are stored beside it so both readings can be reported.
            has_pos_damage = bool(ablation_damage > 1e-10)
            intact_mse = float(np.mean(base_mses))
            raw_recovery = float((ablation_damage - sim_damage) / ablation_damage) if has_pos_damage else float("nan")
            if has_pos_damage:
                recovery = float(np.clip(raw_recovery, -1.0, 1.5))
            else:
                recovery = 0.0

            rows.append(
                {
                    "unit_id": int(neuron_indices[u_i]) if is_native else int(u_i),
                    "group": groups[u_i] if is_native else "random_dir",
                    "rule_features": rule["feature_names"],
                    "detection_auroc": det_auroc,
                    "ablation_damage_mse": ablation_damage,
                    "has_positive_ablation_damage": has_pos_damage,
                    "simulation_recovery": recovery,
                    "simulation_recovery_raw_unclipped": raw_recovery,
                    "simulation_damage_mse": sim_damage,
                    "intact_mse": intact_mse,
                    "ablation_damage_rel_intact": float(ablation_damage / (intact_mse + 1e-12)),
                    "r2_test": float(
                        1.0 - np.sum((y_act - pred_test) ** 2) / (np.sum((y_act - y_act.mean()) ** 2) + 1e-12)
                    ),
                }
            )
        return rows

    native_rows = _eval_unit_group(nat_disc, nat_test, is_native=True)
    rand_rows = _eval_unit_group(rnd_disc, rnd_test, is_native=False)

    def _build_eval_summary(nat_sub: List[Dict[str, Any]], rnd_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        nat_pos = [r["simulation_recovery"] for r in nat_sub if r["has_positive_ablation_damage"]]
        rnd_pos = [r["simulation_recovery"] for r in rnd_sub if r["has_positive_ablation_damage"]]
        return {
            "n_native": len(nat_sub),
            "n_random": len(rnd_sub),
            "native_auroc_ci": paired_bootstrap_ci([r["detection_auroc"] for r in nat_sub]),
            "random_auroc_ci": paired_bootstrap_ci([r["detection_auroc"] for r in rnd_sub]),
            "native_auroc_median_ci": bootstrap_median_ci([r["detection_auroc"] for r in nat_sub]),
            "random_auroc_median_ci": bootstrap_median_ci([r["detection_auroc"] for r in rnd_sub]),
            "native_recovery_ci": paired_bootstrap_ci([r["simulation_recovery"] for r in nat_sub]),
            "random_recovery_ci": paired_bootstrap_ci([r["simulation_recovery"] for r in rnd_sub]),
            "native_recovery_median_ci": bootstrap_median_ci([r["simulation_recovery"] for r in nat_sub]),
            "random_recovery_median_ci": bootstrap_median_ci([r["simulation_recovery"] for r in rnd_sub]),
            "native_positive_damage_count": len(nat_pos),
            "random_positive_damage_count": len(rnd_pos),
            "native_positive_damage_frac": float(len(nat_pos) / max(1, len(nat_sub))),
            "random_positive_damage_frac": float(len(rnd_pos) / max(1, len(rnd_sub))),
            "positive_damage_only_recovery": {
                "native_ci": paired_bootstrap_ci(nat_pos),
                "random_ci": paired_bootstrap_ci(rnd_pos),
                "native_median_ci": bootstrap_median_ci(nat_pos),
                "random_median_ci": bootstrap_median_ci(rnd_pos),
                "stat_native_gt_random": unpaired_mannwhitney_and_effect(nat_pos, rnd_pos, alternative="greater"),
            },
            "stat_auroc_native_gt_random": unpaired_mannwhitney_and_effect(
                [r["detection_auroc"] for r in nat_sub],
                [r["detection_auroc"] for r in rnd_sub],
                alternative="greater",
            ),
            "stat_recovery_native_gt_random": unpaired_mannwhitney_and_effect(
                [r["simulation_recovery"] for r in nat_sub],
                [r["simulation_recovery"] for r in rnd_sub],
                alternative="greater",
            ),
        }

    summary = _build_eval_summary(native_rows, rand_rows)
    rand_native_rows = [r for r in native_rows if r["group"] == "rand"]
    top_native_rows = [r for r in native_rows if r["group"] == "top"]
    if rand_native_rows:
        summary["unbiased_rand_subset"] = _build_eval_summary(rand_native_rows, rand_rows)
    if top_native_rows:
        summary["top_selected_subset"] = _build_eval_summary(top_native_rows, rand_rows)

    return {
        "layer": int(layer),
        "intact_mse_mean": intact_mse_mean,
        "native_units": native_rows,
        "random_units": rand_rows,
        "summary": summary,
    }
