"""Post-hoc audit controls for Run 4 (reports/preregistration-addendum-2026-12-06.md §3; all labelled POST HOC).

Global context:
    Run 4 drew two conclusions without a null.
      (a) Impulse persistence. Steering L31 N213 (+2σ on vel_y) for ONE step, then rolling out freely, left 58%
          of the shift at step 10 in Rayleigh-Benard (RB). This was read as "boundary-condition physics". The
          evidence was a single window, with no control.
      (b) Pair additivity. Steering two neurons together gave ~sum of the single shifts (ratio 0.95, 1.00). The
          pairs were taken from test-set rankings, and there was no CI and no null.
    This module quantifies both against matched random-neuron nulls:
      * Impulse: the frozen unit is run on every ID test trajectory x 3 developed start times. Each of M
        random neurons of the same layer gets an impulse rescaled to the SAME residual-stream norm.
        "Retention" is the sign-aligned step-10 shift over the step-1 shift.
      * RB constraint: with impermeable walls (u_y = 0 at y = 0, L_y), x-periodicity and incompressibility,
        d/dy ∫u_y dx = -∫∂u_x/∂x dx = 0, so ∫u_y dx = 0 at every height. The domain-mean u_y of the true flow
        is therefore exactly 0. Any retained mean-u_y offset in RB is a constraint VIOLATION, not physics. It is
        reported relative to the RMS of the true u_y field.
      * Pairs: the original pairs, with window-bootstrap CIs, against M random same-layer pairs steered at
        +2σ each (σ = Discovery std). This tests whether additivity is specific to the chosen pairs or a
        generic property of near-linear small perturbations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.observables import compute_global_observable_scalars

CONTROL_SEED = 20261206  # same pre-specified seed as the H6 replication (addendum §2)
UY = 4  # channel index of vel_y in GPhyT's canonical 5-channel layout (observables.py)


def _rollout(model: nn.Module, win: TrajectoryWindow, obs_name: str, steer: Optional[Tuple[int, List[int], List[float]]],
             impulse_only: bool, n_steps: int, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """Autoregressive rollout. Returns (n_steps, 2): [target observable, domain-mean normalized u_y] per step."""
    x = win.x.unsqueeze(0).to(device=device, dtype=dtype)
    out = np.zeros((n_steps, 2))
    for k in range(n_steps):
        with temporary_hooks(model) as hm:
            if steer is not None and (k == 0 or not impulse_only):
                hm.intervene_steer_neurons(steer[0], steer[1], steer[2], mode="add")
            y = model(x)
        out[k, 0] = float(compute_global_observable_scalars(y, last_input_frame=x[:, -1:])[obs_name].float().item())
        out[k, 1] = float(y[0, 0, ..., UY].float().mean().item())
        x = torch.cat([x[:, 1:], y], dim=1)
    return out


def aligned_retention(d: np.ndarray) -> float:
    """Sign-aligned retention of a (W, T) shift array: mean_w(d_T * sgn d_1) / mean_w |d_1| (ratio of means)."""
    s = np.sign(d[:, 0])
    return float(np.mean(d[:, -1] * s) / (np.mean(np.abs(d[:, 0])) + 1e-30))


def cluster_bootstrap_ci(values_by_cluster: Dict[Any, np.ndarray], stat, n_boot: int = 10_000, seed: int = 0) -> Dict[str, float]:
    """Percentile CI that resamples whole clusters (trajectories), so windows of one trajectory stay together."""
    keys = list(values_by_cluster)
    rng = np.random.default_rng(seed)
    full = stat(np.concatenate([values_by_cluster[k] for k in keys]))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        boots.append(stat(np.concatenate([values_by_cluster[keys[i]] for i in pick])))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"estimate": float(full), "ci95_lo": float(lo), "ci95_hi": float(hi), "n_clusters": len(keys), "n_boot": n_boot}


@torch.inference_mode()
def impulse_control(model: nn.Module, wins: Sequence[TrajectoryWindow], layer: int, neuron: int, sigma: float, obs_name: str,
                    device: torch.device, dtype: torch.dtype, m_controls: int = 20, n_steps: int = 10, logger: Any = None) -> Dict[str, Any]:
    """Impulse (step-1-only) steering of the target vs M norm-matched random neurons, plus the RB ∫u_y dx check."""
    w_down = get_mlp_modules(model, layer)[3].weight.detach().float()  # (d_model, d_mlp) down-projection W_down
    d_mlp = w_down.shape[1]
    tgt_delta = 2.0 * sigma
    res_norm = abs(tgt_delta) * float(w_down[:, neuron].norm())
    rng = np.random.default_rng([CONTROL_SEED, layer, neuron])
    ctrl_ids = [int(c) for c in rng.permutation(d_mlp) if int(c) != neuron][:m_controls]
    ctrl_deltas = [res_norm / (float(w_down[:, c].norm()) + 1e-12) for c in ctrl_ids]

    base, tgt, truth_uy, truth_rms = [], [], [], []
    ctrl = np.zeros((m_controls, len(wins), n_steps, 2))
    for wi, w in enumerate(wins):
        b = _rollout(model, w, obs_name, None, True, n_steps, device, dtype)
        base.append(b)
        tgt.append(_rollout(model, w, obs_name, (layer, [neuron], [tgt_delta]), True, n_steps, device, dtype))
        for ci, (c, dc) in enumerate(zip(ctrl_ids, ctrl_deltas)):
            ctrl[ci, wi] = _rollout(model, w, obs_name, (layer, [c], [dc]), True, n_steps, device, dtype)
        y_true = w.y[:n_steps, ..., UY].float()  # (T, H, W) normalized ground-truth u_y
        truth_uy.append(y_true.mean(dim=(1, 2)).numpy())
        truth_rms.append(y_true.std(dim=(1, 2)).numpy())
        if logger is not None:
            logger.info("    impulse window %d/%d (%s traj %d t0=%d) done", wi + 1, len(wins), w.dataset_name, w.trajectory_id, w.time_idx)
    base, tgt = np.asarray(base), np.asarray(tgt)
    truth_uy, truth_rms = np.asarray(truth_uy), np.asarray(truth_rms)
    d_tgt = tgt[..., 0] - base[..., 0]  # (W, T) target-observable shift
    d_ctrl = ctrl[..., 0] - base[None, ..., 0]  # (M, W, T)

    out: Dict[str, Any] = {"layer": layer, "neuron": neuron, "observable": obs_name, "sigma": sigma, "delta": tgt_delta,
                           "residual_norm": res_norm, "control_ids": ctrl_ids, "n_steps": n_steps,
                           "windows": [{"dataset": w.dataset_name, "trajectory_id": int(w.trajectory_id), "t0": int(w.time_idx)} for w in wins],
                           "by_dataset": {}}
    for ds in sorted({w.dataset_name for w in wins}):
        idx = np.array([i for i, w in enumerate(wins) if w.dataset_name == ds])
        by_traj = {}
        for i in idx:
            by_traj.setdefault(int(wins[i].trajectory_id), []).append(i)
        r_tgt = aligned_retention(d_tgt[idx])
        r_ctrl = np.array([aligned_retention(d_ctrl[c, idx]) for c in range(m_controls)])
        rec: Dict[str, Any] = {
            "n_windows": int(len(idx)), "n_trajectories": len(by_traj),
            "target_retention": cluster_bootstrap_ci({t: d_tgt[ii] for t, ii in by_traj.items()}, lambda a: aligned_retention(a.reshape(-1, n_steps))),
            "target_retention_per_window": [float(d_tgt[i, -1] / d_tgt[i, 0]) if abs(d_tgt[i, 0]) > 0 else float("nan") for i in idx],
            "control_retention": r_ctrl.tolist(),
            "control_retention_median": float(np.median(r_ctrl)),
            "control_retention_q05_q95": [float(np.quantile(r_ctrl, 0.05)), float(np.quantile(r_ctrl, 0.95))],
            "target_retention_percentile_in_controls": float(np.mean(r_ctrl <= r_tgt)),
            "target_step1_shift_mean_abs": float(np.mean(np.abs(d_tgt[idx, 0]))),
            "control_step1_shift_mean_abs_median": float(np.median(np.mean(np.abs(d_ctrl[:, idx, 0]), axis=1))),
        }
        if ds == "rayleigh_benard":
            # Domain-mean u_y offset vs the truth (whose physical domain mean is exactly 0), in units of true u_y RMS.
            rms = truth_rms[idx] + 1e-12
            rec["rb_mean_uy_offset_over_true_rms"] = {
                "truth_definition": "(mean_pred_uy - mean_true_uy) / std_pixels(true_uy), normalized units (std scale cancels)",
                "base_step1": float(np.median(np.abs(base[idx, 0, 1] - truth_uy[idx, 0]) / rms[:, 0])),
                "base_step10": float(np.median(np.abs(base[idx, -1, 1] - truth_uy[idx, -1]) / rms[:, -1])),
                "impulse_step1": float(np.median(np.abs(tgt[idx, 0, 1] - truth_uy[idx, 0]) / rms[:, 0])),
                "impulse_step10": float(np.median(np.abs(tgt[idx, -1, 1] - truth_uy[idx, -1]) / rms[:, -1])),
                "aggregation": "median over RB windows",
            }
        out["by_dataset"][ds] = rec
    out["raw"] = {"base": base.tolist(), "target": tgt.tolist(), "truth_mean_uy": truth_uy.tolist(), "truth_rms_uy": truth_rms.tolist(),
                  "control_shift_obs": d_ctrl.tolist()}
    return out


@torch.inference_mode()
def _pair_shifts(model: nn.Module, wins: Sequence[TrajectoryWindow], layer: int, a: int, b: int, da: float, db: float, obs_name: str,
                 device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """Per-window one-step shifts (W, 3): [a alone, b alone, a+b together] of the observable, vs the unsteered model."""
    res = np.zeros((len(wins), 3))
    for wi, w in enumerate(wins):
        x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
        base = float(compute_global_observable_scalars(model(x), last_input_frame=x[:, -1:])[obs_name].float().item())
        for j, (idx, dl) in enumerate((([a], [da]), ([b], [db]), ([a, b], [da, db]))):
            with temporary_hooks(model) as hm:
                hm.intervene_steer_neurons(layer, idx, dl, mode="add")
                y = model(x)
            res[wi, j] = float(compute_global_observable_scalars(y, last_input_frame=x[:, -1:])[obs_name].float().item()) - base
    return res


def additivity_stats(s: np.ndarray) -> Dict[str, float]:
    """Additivity ratio mean(ab)/(mean(a)+mean(b)) and normalized interaction |mean(ab-a-b)|/(|mean a|+|mean b|)."""
    ma, mb, mab = s[:, 0].mean(), s[:, 1].mean(), s[:, 2].mean()
    return {"ratio": float(mab / (ma + mb + 1e-30)), "interaction": float(abs(np.mean(s[:, 2] - s[:, 0] - s[:, 1])) / (abs(ma) + abs(mb) + 1e-30)),
            "shift_a": float(ma), "shift_b": float(mb), "shift_pair": float(mab)}


def pair_additivity_null(model: nn.Module, wins: Sequence[TrajectoryWindow], pairs: Sequence[Dict[str, Any]], stds: Dict[int, np.ndarray],
                         device: torch.device, dtype: torch.dtype, m_null: int = 30, n_boot: int = 10_000, logger: Any = None) -> List[Dict[str, Any]]:
    """Original pairs (window-bootstrap CI) vs M random same-layer pairs, each neuron steered +2σ (Discovery std)."""
    out = []
    for p in pairs:
        L, a, b, obs = int(p["layer"]), int(p["neuron_a"]), int(p["neuron_b"]), p["observable"]
        s = _pair_shifts(model, wins, L, a, b, 2.0 * p["sigma_a"], p["sign_b"] * 2.0 * p["sigma_b"], obs, device, dtype)
        rng = np.random.default_rng(0)
        boots = [additivity_stats(s[rng.integers(0, len(s), len(s))]) for _ in range(n_boot)]
        rng_n = np.random.default_rng([CONTROL_SEED, L, a, b])
        pool = [int(c) for c in rng_n.permutation(len(stds[L])) if int(c) not in (a, b)]
        null = []
        for k in range(m_null):
            c1, c2 = pool[2 * k], pool[2 * k + 1]
            null.append(additivity_stats(_pair_shifts(model, wins, L, c1, c2, 2.0 * float(stds[L][c1]), 2.0 * float(stds[L][c2]), obs, device, dtype)) | {"pair": [c1, c2]})
        st = additivity_stats(s)
        null_int = np.array([n["interaction"] for n in null])
        rec = {"layer": L, "observable": obs, "neuron_a": a, "neuron_b": b, "sign_b": p["sign_b"], "n_windows": len(wins), **st,
               "ratio_ci95": [float(np.percentile([x["ratio"] for x in boots], 2.5)), float(np.percentile([x["ratio"] for x in boots], 97.5))],
               "interaction_ci95": [float(np.percentile([x["interaction"] for x in boots], 2.5)), float(np.percentile([x["interaction"] for x in boots], 97.5))],
               "null_ratio_median": float(np.median([n["ratio"] for n in null])),
               "null_ratio_q05_q95": [float(np.quantile([n["ratio"] for n in null], 0.05)), float(np.quantile([n["ratio"] for n in null], 0.95))],
               "null_interaction_median": float(np.median(null_int)),
               "target_interaction_percentile_in_null": float(np.mean(null_int <= st["interaction"])),
               "per_window_shifts": s.tolist(), "null": null}
        out.append(rec)
        if logger is not None:
            logger.info("    pair L%d N%d+N%d (%s): ratio=%.3f [%.3f, %.3f] | null ratio median %.3f | interaction pct %.2f",
                        L, a, b, obs, rec["ratio"], *rec["ratio_ci95"], rec["null_ratio_median"], rec["target_interaction_percentile_in_null"])
    return out


def frozen_units_from_run4(results_dir: Path, variant: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Read the exact impulse unit and pairs Run 4 used (frozen; no re-selection) plus their Discovery σ."""
    r4 = json.loads((results_dir / f"run4_ablations_{variant}.json").read_text(encoding="utf-8"))
    ver = json.loads((results_dir / f"run1_steering_verified_{variant}.json").read_text(encoding="utf-8"))["verified_neurons"]
    sig = {(int(e["layer"]), int(e["neuron"])): float(e["neuron_std"]) for e in ver}
    m = re.match(r"L(\d+) N(\d+) \((\w+)\)", r4["impulse_vs_sustained_rollout"]["neuron"])
    L, n, obs = int(m.group(1)), int(m.group(2)), m.group(3)
    unit = {"layer": L, "neuron": n, "observable": obs, "sigma": sig[(L, n)]}
    pairs = [p | {"sigma_a": sig[(int(p["layer"]), int(p["neuron_a"]))], "sigma_b": sig[(int(p["layer"]), int(p["neuron_b"]))]}
             for p in r4["pair_circuit_steering"]]
    return unit, pairs


def run_audit_controls_main(cfg: Any, variant: str, dtype_name: str, norm: str, split_datasets: Sequence[str],
                            skip_finetune: bool = False, finetune_seeds: Sequence[int] = (43, 44)) -> Dict[str, Any]:
    """Phase `audit_controls`: impulse + RB-constraint control, pair-additivity null, extra fine-tune seeds."""
    import gc

    from gphyt_interp.experiments import run4_recovery_finetune
    from gphyt_interp.logging_utils import setup_run_logger
    from gphyt_interp.model_loader import load_gphyt_model
    from gphyt_interp.pipeline import load_curated_splits, save_json
    from gphyt_interp.sparsity import estimate_discovery_neuron_baselines

    logger = setup_run_logger(f"audit_controls_{variant}", cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    id_ds = ["rayleigh_benard", "shear_flow"]
    unit, pairs = frozen_units_from_run4(cfg.results_dir, variant)
    logger.info("Frozen Run-4 impulse unit %s and pairs %s (POST-HOC controls)", unit, [(p["layer"], p["neuron_a"], p["neuron_b"]) for p in pairs])

    # Impulse windows: every ID test trajectory x the 3 developed start times (t0 > 0) of a 4-window linspace grid.
    roll = load_curated_splits(cfg, datasets=id_ds, n_steps_output=10, max_windows_per_traj=4, normalization=norm)
    imp_wins = [w for w in roll["test"] if w.time_idx > 0]
    # Pair windows: exactly Run 4's `mode_eval_wins` (ID test, 2 windows per trajectory, first 12).
    pw = load_curated_splits(cfg, datasets=id_ds, n_steps_output=1, max_windows_per_traj=2, normalization=norm)
    pair_wins = [w for w in pw["test"] if w.dataset_name in id_ds][:12]
    logger.info("Impulse windows: %d | pair windows: %d", len(imp_wins), len(pair_wins))

    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True).eval()
    imp = impulse_control(model, imp_wins, unit["layer"], unit["neuron"], unit["sigma"], unit["observable"], device, dtype, logger=logger)
    for ds, rec in imp["by_dataset"].items():
        logger.info("  impulse %s: target retention %.3f [%.3f, %.3f] | control median %.3f (q05-q95 %s) | pct %.2f", ds,
                    rec["target_retention"]["estimate"], rec["target_retention"]["ci95_lo"], rec["target_retention"]["ci95_hi"],
                    rec["control_retention_median"], [round(v, 3) for v in rec["control_retention_q05_q95"]], rec["target_retention_percentile_in_controls"])
    layers = sorted({int(p["layer"]) for p in pairs})
    base_stats = estimate_discovery_neuron_baselines(model, pw["discovery"][:24], layers, device, dtype)
    stds = {L: base_stats[L]["std"].float().cpu().numpy() for L in layers}
    pair_res = pair_additivity_null(model, pair_wins, pairs, stds, device, dtype, logger=logger)
    out = {"variant": variant, "label": "POST-HOC audit controls (addendum 2026-12-06 §3)", "impulse": imp, "pair_additivity": pair_res}
    save_json(cfg.results_dir / f"audit_controls_{variant}.json", out)
    logger.info("Saved audit_controls_%s.json", variant)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not skip_finetune:
        ft = load_curated_splits(cfg, datasets=list(split_datasets), n_steps_output=1, max_windows_per_traj=3, normalization=norm)
        ft_roll = load_curated_splits(cfg, datasets=list(split_datasets), n_steps_output=10, max_windows_per_traj=1, normalization=norm)
        for s in finetune_seeds:
            logger.info("Recovery fine-tune GPhyT-S seed %d", s)
            run4_recovery_finetune(cfg, variant="S", dtype_name="float32", splits=ft, rollout_test_windows=ft_roll["test"], seed=int(s))
    return out
