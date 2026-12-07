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
    * New keys that only the clean run has: per-channel NMSE, the |a| ranking, final-step NMSE, the K = 100 %
      identity / Haar round-trip floor (see `sparsity.run_sparsity_sweep`).
"""

from __future__ import annotations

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
        rows = []
        for r in h["topk_sweep"]:
            raw = r.get("raw", {})
            per_ch = {c: float(np.mean(raw[c]["traj_nmse_per_channel"]) / intact_ch)
                      for c in ("native", "native_abs", "orth_q", "random_k", "complement", "pca") if raw.get(c)}
            rows.append({"k_fraction": r["k_fraction"], "per_channel_ratio": per_ch, "native_abs_ratio": r.get("native_abs_ratio")})
        out[horizon] = {"rows": rows, "rotation_roundtrip_floor": h.get("rotation_roundtrip_floor"), "n_pca_tokens": h.get("n_pca_tokens")}
    return out


def compare_rotation(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Per layer: old vs new Hungarian cosine, null mean and p-value of the rotation-recovery test (H2b)."""
    return {L: {k: _pair(old["layers"][L].get(k), new["layers"][L].get(k)) for k in ROTATION_KEYS}
            for L in old.get("layers", {}) if L in new.get("layers", {})}


def compare_census(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Mean native vs random selectivity (Pearson and Spearman) of the 163,840-neuron census (H3a)."""
    return {k: _pair(old[k]["mean"], new[k]["mean"]) for k in CENSUS_KEYS if k in old and k in new}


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
        out["sparsity_new_metrics"] = new_metrics_summary(sn)
        out["old_has_unwritten_key_loss_convention"] = "loss_convention" in so
        out["new_has_unwritten_key_loss_convention"] = "loss_convention" in sn
    ro, rn = _load(old_dir, "rotation"), _load(new_dir, "rotation")
    if ro and rn:
        out["rotation"] = compare_rotation(ro, rn)
    co, cn = _load(old_dir, "census"), _load(new_dir, "census")
    if co and cn:
        out["census"] = compare_census(co, cn)
    for horizon, rec in out.get("sparsity", {}).items():
        logger.info("%s: same trajectories=%s, intact NMSE rel diff=%s, max |rel diff| excl. PCA=%s", horizon,
                    rec["same_trajectories"], rec["intact_nmse"]["rel_diff"], rec["max_abs_rel_diff_excluding_pca"])
    path = new_dir / f"consistency_{variant}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Saved %s", path)
    return out
