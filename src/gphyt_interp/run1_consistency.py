"""
Old-vs-clean Run-1 consistency comparison (audit addendum section 3, item 1; post hoc, descriptive).

Global context:
    The original `results/run1_*_XL.json` files contain a key (`loss_convention`) that no committed code writes, so
    their provenance is broken. `--phase run1_clean --results-subdir run1_clean_rerun` re-runs Run 1 from committed
    code into `results/run1_clean_rerun/`. This module lines the two runs up so the paper can say how far the
    published numbers move when regenerated from committed code. No pass/fail threshold was pre-specified, so the
    comparison is reported descriptively.

Expected, by-design differences (not provenance breaks):
    * PCA ratios: the clean code fits PCA on >= 8,192 Discovery tokens instead of 2,048 (full rank 5,120).
    * New keys that only the clean run has: per-channel NMSE, the |a| ranking, final-step NMSE. The K = 100 %
      identity / Haar round-trip floor is measured in its own file (`run1_floor_<variant>.json`, R1.6), because
      the copy inside run1_sparsity_<variant>.json was 1 by construction (the hook skipped K = d_mlp).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Sparsity conditions shared by both versions of run1_sparsity_<variant>.json (per-K pooled ratio-of-means).
SPARSITY_KEYS = ("native_ratio", "orth_q_ratio", "random_k_ratio", "complement_ratio", "pca_ratio")
ROTATION_KEYS = ("mean_hungarian_cos", "null_mean_cos", "p_value_vs_null")
CENSUS_KEYS = ("overall_native_corr_ci", "overall_random_corr_ci", "overall_native_spearman_ci", "overall_random_spearman_ci")


def _pair(old: Optional[float], new: Optional[float]) -> Dict[str, Optional[float]]:
    """Old value, new value and the relative difference new/old - 1 (None when either side is missing or old is 0)."""
    rel = float(new / old - 1.0) if old not in (None, 0) and new is not None else None
    return {"old": old, "new": new, "rel_diff": rel}


def compare_sparsity(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Per horizon and K: old vs new pooled ratios of every condition, plus whether the test trajectories match."""
    out: Dict[str, Any] = {}
    for horizon in ("step1", "rollout10"):
        if horizon not in old or horizon not in new:
            continue
        o, n = old[horizon], new[horizon]
        new_by_k = {round(r["k_fraction"], 6): r for r in n["topk_sweep"]}
        rows: List[Dict[str, Any]] = []
        for r_old in o["topk_sweep"]:
            r_new = new_by_k.get(round(r_old["k_fraction"], 6))
            if r_new is None:
                continue
            rows.append({"k_fraction": r_old["k_fraction"], **{k: _pair(r_old.get(k), r_new.get(k)) for k in SPARSITY_KEYS}})
        non_pca = [abs(r[k]["rel_diff"]) for r in rows for k in SPARSITY_KEYS if k != "pca_ratio" and r[k]["rel_diff"] is not None]
        out[horizon] = {
            "same_trajectories": o["intact"].get("trajectory_ids") == n["intact"].get("trajectory_ids"),
            "intact_nmse": _pair(o["intact"]["nmse_ci"]["mean"], n["intact"]["nmse_ci"]["mean"]),
            "rows": rows,
            "max_abs_rel_diff_excluding_pca": float(max(non_pca)) if non_pca else None,
            "pca_rel_diff": [r["pca_ratio"]["rel_diff"] for r in rows],
        }
    return out


def new_metrics_summary(new: Dict[str, Any]) -> Dict[str, Any]:
    """Quantities only the clean run stores: per-channel (preregistered primary) ratios, |a| ranking, round-trip floor."""
    out: Dict[str, Any] = {}
    for horizon in ("step1", "rollout10"):
        h = new.get(horizon)
        if not h:
            continue
        intact_ch = float(np.mean(h["intact"]["traj_nmse_per_channel"]))
        intact_final = float(np.mean(h["intact"]["traj_nmse_final_step"]))  # final rollout step only (field NMSE)
        rows = []
        for r in h["topk_sweep"]:
            raw = r.get("raw", {})
            conds = [c for c in ("native", "native_abs", "orth_q", "random_k", "complement", "pca") if raw.get(c)]
            per_ch = {c: float(np.mean(raw[c]["traj_nmse_per_channel"]) / intact_ch) for c in conds}
            final = {c: float(np.mean(raw[c]["traj_nmse_final_step"]) / intact_final) for c in conds}
            # H2a vs the (now full-rank) PCA basis: trajectories where native Top-K has lower field NMSE than PCA Top-K.
            nat_vs_pca = (int(np.sum(np.asarray(r["traj_native_nmse"]) < np.asarray(r["traj_pca_nmse"])))
                          if r.get("traj_pca_nmse") else None)
            rows.append({"k_fraction": r["k_fraction"], "per_channel_ratio": per_ch, "final_step_field_ratio": final,
                         "native_abs_ratio": r.get("native_abs_ratio"), "n_native_better_than_pca": nat_vs_pca,
                         "n_trajectories": len(r["traj_native_nmse"])})
        # The floor stored in this file by the first clean run is 1 by construction (the hook skipped K = d_mlp);
        # the measured floor comes from run1_floor_<variant>.json (see run_run1_consistency).
        out[horizon] = {"rows": rows, "n_pca_tokens": h.get("n_pca_tokens")}
    return out


def compare_bands(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Central percentile-band mean-ablation ratios, old vs new, per horizon.

    The band thresholds are Discovery quantiles estimated from the same token sample as PCA (2,048 tokens in the
    original run, 8,192 in the clean code), so these ratios are expected to move; they are not a provenance test.
    """
    out: Dict[str, Any] = {}
    for horizon in ("step1", "rollout10"):
        ob = {b["band"]: b["nmse_ratio"] for b in (old.get(horizon) or {}).get("percentile_bands", [])}
        nb = {b["band"]: b["nmse_ratio"] for b in (new.get(horizon) or {}).get("percentile_bands", [])}
        rows = [{"band": k, **_pair(ob[k], nb[k])} for k in ob if k in nb]
        if rows:
            out[horizon] = {"rows": rows, "max_abs_rel_diff": max(abs(r["rel_diff"]) for r in rows if r["rel_diff"] is not None)}
    return out


def compare_rotation(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Per layer: old vs new Hungarian cosine, null mean and p-value of the rotation-recovery test (H2b)."""
    return {L: {k: _pair(old["layers"][L].get(k), new["layers"][L].get(k)) for k in ROTATION_KEYS}
            for L in old.get("layers", {}) if L in new.get("layers", {})}


def compare_census(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Mean native vs random selectivity (Pearson and Spearman) of the 163,840-neuron census (H3a)."""
    return {k: _pair(old[k]["mean"], new[k]["mean"]) for k in CENSUS_KEYS if k in old and k in new}


def max_shared_numeric_rel_diff(old: Any, new: Any) -> Dict[str, Any]:
    """Largest relative difference over every numeric leaf present at the same path in both JSON trees.

    Local explanation:
        Keys only one side has (the clean code stores extra raw arrays) are counted, not compared. Booleans are
        skipped. Relative difference is |new - old| / max(|old|, 1e-12), so exact reproduction gives 0.
    """
    worst = {"max_rel_diff": 0.0, "path": None, "n_compared": 0, "n_only_old": 0, "n_only_new": 0}

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            worst["n_only_old"] += len(set(a) - set(b))
            worst["n_only_new"] += len(set(b) - set(a))
            for k in set(a) & set(b):
                walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            worst["n_compared"] += 1
            if np.isnan(a) and np.isnan(b):
                return
            rel = abs(b - a) / max(abs(a), 1e-12)
            if rel > worst["max_rel_diff"] or np.isnan(rel):
                worst["max_rel_diff"], worst["path"] = float(rel), path

    walk(old, new, "")
    return worst


def h1_per_channel(new: Dict[str, Any], n_boot: int = 10_000) -> Dict[str, Any]:
    """H1 at Top-20 % (1-step) on the preregistered primary metric (per-channel NMSE), per trajectory.

    Local explanation:
        The 2026-12-05 run saved only channel-pooled NMSE for sparsified conditions, so the audit's H1 verdict
        (`audit_reanalysis.sparsity_reanalysis`) used the pooled metric. The clean run stores per-channel NMSE for
        every condition, so the same five aggregations (`ratio_aggregates`) can be computed on the preregistered
        metric. A second reading drops the quiescent t0 = 0 windows (per-window values, `window_t0` > 0), where
        per-channel NMSE divides by a near-zero velocity power (+1e-6 floor) in Rayleigh-Benard.
    """
    from .audit_reanalysis import ratio_aggregates  # local import: audit_reanalysis is the single home of H1 aggregation

    h = new.get("step1") or {}
    k20 = next((r for r in h.get("topk_sweep", []) if abs(r["k_fraction"] - 0.20) < 1e-9), None)
    if not k20 or not k20.get("raw"):
        return {}
    intact = h["intact"]
    ids = list(intact["trajectory_ids"])
    wid, dev = np.asarray(intact["window_traj_ids"]), np.asarray(intact["window_t0"]) > 0
    keep = [t for t in ids if np.any((wid == t) & dev)]  # trajectories with at least one developed window

    def dev_traj(win_vals: List[float]) -> List[float]:
        """Per-trajectory mean over developed (t0 > 0) windows, in `keep` order (same rule as aggregate_by_trajectory)."""
        v = np.asarray(win_vals, dtype=np.float64)
        return [float(v[(wid == t) & dev].mean()) for t in keep]

    out: Dict[str, Any] = {"k_fraction": 0.20, "n_trajectories_all": len(ids), "n_trajectories_developed": len(keep)}
    for cond in ("native", "native_abs"):
        raw = k20["raw"].get(cond)
        if not raw:
            continue
        readings = (("all_windows", ids, raw["traj_nmse_per_channel"], intact["traj_nmse_per_channel"]),
                    ("developed_t0_gt_0", keep, dev_traj(raw["win_nmse_per_channel"]), dev_traj(intact["win_nmse_per_channel"])))
        for name, tids, num, den in readings:
            agg = ratio_aggregates(tids, num, den, n_boot)
            out[f"{cond}/{name}"] = {k: agg[k] for k in ("pooled_ratio_of_means", "median", "per_dataset_median", "populations")}
    return out


def run_run1_consistency(results_dir: Path, subdir: str, variant: str, logger: logging.Logger) -> Dict[str, Any]:
    """Phase `run1_consistency`: compare results/run1_*_<variant>.json with results/<subdir>/run1_*_<variant>.json."""
    def _load(folder: Path, name: str) -> Optional[Dict[str, Any]]:
        p = folder / f"run1_{name}_{variant}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    old_dir, new_dir = results_dir, results_dir / subdir
    out: Dict[str, Any] = {"variant": variant, "old_dir": str(old_dir.name), "new_dir": f"{old_dir.name}/{subdir}",
                           "note": "Post hoc, descriptive; no threshold was pre-specified. PCA changes by design (>= 8,192 tokens)."}
    so, sn = _load(old_dir, "sparsity"), _load(new_dir, "sparsity")
    if so and sn:
        out["sparsity"] = compare_sparsity(so, sn)
        out["percentile_bands"] = compare_bands(so, sn)
        out["sparsity_new_metrics"] = new_metrics_summary(sn)
        out["h1_per_channel"] = h1_per_channel(sn)  # preregistered primary metric, per-trajectory H1 aggregations
        out["old_has_unwritten_key_loss_convention"] = "loss_convention" in so
        out["new_has_unwritten_key_loss_convention"] = "loss_convention" in sn
    floor = _load(new_dir, "floor")  # R1.6, K = 100 % rotation round trip measured with force_roundtrip (2026-12-07)
    if floor:
        out["rotation_roundtrip_floor"] = {h: floor[h] for h in ("step1", "rollout10") if h in floor}
    ro, rn = _load(old_dir, "rotation"), _load(new_dir, "rotation")
    if ro and rn:
        out["rotation"] = compare_rotation(ro, rn)
    co, cn = _load(old_dir, "census"), _load(new_dir, "census")
    if co and cn:
        out["census"] = compare_census(co, cn)
    # Census activation arrays (.npz, not in git): byte-level identity via SHA-256.
    npz_old, npz_new = old_dir / f"run1_census_{variant}.npz", new_dir / f"run1_census_{variant}.npz"
    if npz_old.exists() and npz_new.exists():
        sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()  # noqa: E731
        out["census_npz_sha256_identical"] = sha(npz_old) == sha(npz_new)
    # Every stage file, leaf by leaf over shared keys (subcircuits and eval_recovery have no hand-picked summary).
    out["all_shared_numbers"] = {}
    for name in ("sparsity", "rotation", "census", "subcircuits", "eval_recovery"):
        old_f, new_f = _load(old_dir, name), _load(new_dir, name)
        if old_f and new_f:
            out["all_shared_numbers"][name] = max_shared_numeric_rel_diff(old_f, new_f)
    for horizon, rec in out.get("sparsity", {}).items():
        logger.info("%s: same trajectories=%s, intact NMSE rel diff=%s, max |rel diff| excl. PCA=%s", horizon,
                    rec["same_trajectories"], rec["intact_nmse"]["rel_diff"], rec["max_abs_rel_diff_excluding_pca"])
    path = new_dir / f"consistency_{variant}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Saved %s", path)
    return out
