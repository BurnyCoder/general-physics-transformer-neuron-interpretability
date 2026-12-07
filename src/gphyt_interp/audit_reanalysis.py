"""
Offline audit re-analysis of the 2026-12-05 result JSONs (`--phase audit_reanalysis`; no GPU, no new data).

Global context:
    Implements the literal evaluation rules of `reports/preregistration-addendum-2026-12-06.md` §1 on the
    stored results so every corrected verdict in the paper, README and site comes from a script that reads
    `results/` (never hand-typed). All analyses here are `[Audit / Post-Hoc]`: the audit saw the old
    numbers before choosing them, so they are reported side by side, never cherry-picked.
      * H1 / H2a: per-trajectory NMSE ratios under five aggregations with dataset-stratified bootstrap CIs,
        and the preregistered complement / random-K Wilcoxon tests with Holm across K.
      * H2b: the preregistered "recovery > random orthogonal null, p < 0.001" rule.
      * H3c: exact n = 4 Spearman p for the scale trend.
      * H4: exact sign test + Wilcoxon for both the gradient- and correlation-selected steering comparisons.
      * H5: recovery with and without the zero-fill of units whose single-neuron ablation damage is ~0.
      * H6: literal-preregistration vs amended (as published) flags for all 21 frozen candidates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

from gphyt_interp.stats import exact_spearman, holm_bonferroni

ID_DATASETS = ("rayleigh_benard", "shear_flow")
TRL = "turbulent_radiative_layer_2D"
CONDITIONS = ("native", "orth_q", "pca", "random_k", "complement")


# =====================================================================================================
# Generic helpers
# =====================================================================================================
def _ds(traj_id: str) -> str:
    """Dataset name of a `"dataset:traj"` trajectory key."""
    return traj_id.split(":")[0]


def _geomean(x: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(np.maximum(x, 1e-300)))))


def stratified_bootstrap_ci(values: np.ndarray, strata: Sequence[str], fn, n_boot: int = 10_000, seed: int = 0) -> Dict[str, float]:
    """Percentile CI of `fn(values)` resampling trajectories WITH replacement inside each dataset stratum.

    Local explanation:
        Keeps each dataset's trajectory count fixed per resample, so the CI reflects trajectory sampling
        noise without letting a resample drop a whole dataset (the populations have 2-9 trajectories each).
    """
    v = np.asarray(values, dtype=np.float64)
    groups = [np.flatnonzero(np.asarray(strata) == s) for s in sorted(set(strata))]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        boots[b] = fn(v[idx])
    return {"estimate": float(fn(v)), "ci_low": float(np.quantile(boots, 0.025)), "ci_high": float(np.quantile(boots, 0.975)), "n": int(len(v))}


def pooled_ratio_ci(traj_ids: Sequence[str], num: Sequence[float], den: Sequence[float], n_boot: int = 2_000) -> Dict[str, float]:
    """Dataset-stratified bootstrap CI of the pooled ratio-of-means mean(num) / mean(den).

    Local explanation:
        Rows `[num_i, den_i]` are resampled together (paired), so each resample keeps a trajectory's sparse and
        intact NMSE side by side; the statistic is the same pooled ratio the original figures plot.
    Global context:
        Gives Figure 1 error bars for the pooled ratios; the per-trajectory medians with CIs are in Figure 7.
    """
    pairs = np.column_stack([np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)])
    return stratified_bootstrap_ci(pairs, [_ds(t) for t in traj_ids], lambda v: v[:, 0].mean() / v[:, 1].mean(), n_boot)


def ratio_aggregates(traj_ids: Sequence[str], num: Sequence[float], den: Sequence[float], n_boot: int = 10_000) -> Dict[str, Any]:
    """Five aggregations of per-trajectory NMSE ratios: pooled ratio-of-means, median, geomean, per dataset, populations."""
    ids = list(traj_ids)
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    r = n / np.maximum(d, 1e-300)
    ds = [_ds(t) for t in ids]
    out: Dict[str, Any] = {
        "pooled_ratio_of_means": float(n.mean() / d.mean()),
        "median": stratified_bootstrap_ci(r, ds, np.median, n_boot),
        "geomean": stratified_bootstrap_ci(r, ds, _geomean, n_boot),
        "per_trajectory": {t: float(x) for t, x in zip(ids, r)},
        "per_dataset_median": {s: float(np.median(r[np.asarray(ds) == s])) for s in sorted(set(ds))},
        "per_dataset_pooled": {s: float(n[np.asarray(ds) == s].mean() / d[np.asarray(ds) == s].mean()) for s in sorted(set(ds))},
        "denominator_share": {s: float(d[np.asarray(ds) == s].sum() / d.sum()) for s in sorted(set(ds))},
    }
    pops = {"in_distribution": [s in ID_DATASETS for s in ds], "non_trl": [s != TRL for s in ds], "trl": [s == TRL for s in ds]}
    out["populations"] = {}
    for name, mask in pops.items():
        m = np.asarray(mask)
        if m.sum() == 0:
            continue
        out["populations"][name] = {
            "n": int(m.sum()),
            "median": float(np.median(r[m])),
            "geomean": _geomean(r[m]),
            "pooled_ratio_of_means": float(n[m].mean() / d[m].mean()),
            "n_ratio_gt_2": int(np.sum(r[m] > 2.0)),
            "min_ratio": float(r[m].min()),
        }
    return out


def paired_one_sided_wilcoxon(better: Sequence[float], worse: Sequence[float]) -> Dict[str, float]:
    """Exact one-sided Wilcoxon signed-rank that `better` < `worse` (paired by trajectory)."""
    diff = np.asarray(worse, dtype=np.float64) - np.asarray(better, dtype=np.float64)
    res = stats.wilcoxon(diff, alternative="greater", method="exact" if len(diff) <= 25 else "auto")
    return {"p": float(res.pvalue), "n": int(len(diff)), "n_better": int(np.sum(diff > 0))}


# =====================================================================================================
# H1 / H2a — sparsity
# =====================================================================================================
def sparsity_reanalysis(spars: Dict[str, Any], n_boot: int = 10_000) -> Dict[str, Any]:
    """Per-trajectory NMSE-ratio aggregates + preregistered complement / random-K tests for 1-step & 10-step."""
    out: Dict[str, Any] = {"loss_convention_in_json": spars.get("loss_convention")}
    for horizon in ("step1", "rollout10"):
        blk = spars[horizon]
        ids = blk["intact"]["trajectory_ids"]
        den = blk["intact"]["traj_nmse"]
        rows = []
        p_comp, p_rand, p_orth, p_pca = [], [], [], []
        for e in blk["topk_sweep"]:
            row: Dict[str, Any] = {"k_fraction": e["k_fraction"]}
            for c in CONDITIONS:
                row[c] = ratio_aggregates(ids, e[f"traj_{c}_nmse"], den, n_boot)
            row["native_vs_complement"] = paired_one_sided_wilcoxon(e["traj_native_nmse"], e["traj_complement_nmse"])
            row["native_vs_random_k"] = paired_one_sided_wilcoxon(e["traj_native_nmse"], e["traj_random_k_nmse"])
            row["native_vs_orth_q"] = paired_one_sided_wilcoxon(e["traj_native_nmse"], e["traj_orth_q_nmse"])
            row["native_vs_pca"] = paired_one_sided_wilcoxon(e["traj_native_nmse"], e["traj_pca_nmse"])
            row["pca_better_than_native_per_dataset"] = {
                s: bool(row["pca"]["per_dataset_median"][s] < row["native"]["per_dataset_median"][s])
                for s in row["native"]["per_dataset_median"]
            }
            p_comp.append(row["native_vs_complement"]["p"])
            p_rand.append(row["native_vs_random_k"]["p"])
            p_orth.append(row["native_vs_orth_q"]["p"])
            p_pca.append(row["native_vs_pca"]["p"])
            rows.append(row)
        for key, ps in (("native_vs_complement", p_comp), ("native_vs_random_k", p_rand), ("native_vs_orth_q", p_orth), ("native_vs_pca", p_pca)):
            for row, pa in zip(rows, holm_bonferroni(ps)):
                row[key]["p_adj_holm_across_k"] = float(pa)
        out[horizon] = rows

    # H1 literal decision at K = 20% (1-step), under every aggregation.
    k20 = next(r for r in out["step1"] if abs(r["k_fraction"] - 0.20) < 1e-9)
    nat = k20["native"]
    readings = {
        "pooled_ratio_of_means": nat["pooled_ratio_of_means"],
        "median_all": nat["median"]["estimate"],
        "geomean_all": nat["geomean"]["estimate"],
        **{f"median_{p}": v["median"] for p, v in nat["populations"].items()},
    }
    rand_ok = k20["native_vs_random_k"]["p_adj_holm_across_k"] < 0.01
    out["h1_literal_k20"] = {
        "ratio_by_aggregation": readings,
        "falsified_by_ratio_gt_2": {k: bool(v > 2.0) for k, v in readings.items()},
        "beats_random_20_padj_lt_001": bool(rand_ok),
        "per_channel_primary_metric_available": False,
        "note": "Per-channel NMSE (preregistered primary) was not saved for sparsified conditions in the 2026-12-05 run.",
    }
    return out


# =====================================================================================================
# H2b — rotation recovery
# =====================================================================================================
def h2b_reanalysis(rot: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the preregistered H2b rule (recovery > random-orthogonal null, p < 0.001) per layer."""
    layers = {}
    for name, v in rot["layers"].items():
        z = (v["mean_hungarian_cos"] - v["null_mean_cos"]) / max(v["null_std_cos"], 1e-12)
        layers[name] = {
            "recovery_cos": v["mean_hungarian_cos"],
            "null_mean_cos": v["null_mean_cos"],
            "null_std_cos": v["null_std_cos"],
            "n_null": v["n_null"],
            "p_monte_carlo": v["p_value_vs_null"],
            "p_floor": 1.0 / (v["n_null"] + 1),
            "z_vs_null": float(z),
            "subspace_dim": v["subspace_dim"],
            "d_total": v["d_total"],
            "passes_prereg_p_lt_0001": bool(v["mean_hungarian_cos"] > v["null_mean_cos"] and v["p_value_vs_null"] < 0.001),
        }
    padj = holm_bonferroni([v["p_monte_carlo"] for v in layers.values()])
    for (k, v), pa in zip(layers.items(), padj):
        v["p_adj_holm_3_layers"] = float(pa)
    return {
        "layers": layers,
        "prereg_rule_all_layers_pass": all(v["passes_prereg_p_lt_0001"] for v in layers.values()),
        "deviation": "SO(128) on the 128 top-variance neurons instead of the preregistered SO(5120); null = random orthogonal matrices (data-free).",
    }


# =====================================================================================================
# H3c — scale trend
# =====================================================================================================
def h3c_reanalysis(scale_runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Exact n = 4 Spearman (one-sided, cleanliness increases with log params) for each cleanliness metric."""
    order = sorted(scale_runs, key=lambda v: scale_runs[v]["num_params"])
    params = [float(scale_runs[v]["num_params"]) for v in order]
    metrics: Dict[str, List[float]] = {}
    for k in (0.05, 0.10, 0.20):
        # Cleanliness = LOWER NMSE ratio, so correlate log(params) with the NEGATIVE ratio.
        metrics[f"neg_native_ratio_top{int(k * 100)}"] = [-{r["k_fraction"]: r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[k] for v in order]
    metrics["native_mean_abs_corr"] = [scale_runs[v]["census"]["overall_native_corr_ci"]["mean"] for v in order]
    if all("overall_native_spearman_ci" in scale_runs[v]["census"] for v in order):
        # Preregistered selectivity (H3a definition): mean over layers of each neuron's max Spearman |rho| over observables.
        metrics["native_mean_abs_spearman"] = [scale_runs[v]["census"]["overall_native_spearman_ci"]["mean"] for v in order]
        # POST-HOC control (audit 2026-12-07): does the same trend appear for random orthogonal directions?
        # If yes, a rising native selectivity is not evidence that native neurons specifically become cleaner.
        metrics["random_mean_abs_spearman"] = [scale_runs[v]["census"]["overall_random_spearman_ci"]["mean"] for v in order]
        metrics["native_minus_random_mean_abs_spearman"] = [a - b for a, b in zip(metrics["native_mean_abs_spearman"], metrics["random_mean_abs_spearman"])]
    per_ds: Dict[str, List[float]] = {}
    for v in order:
        e10 = {r["k_fraction"]: r for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.10]
        for s, pr in e10.get("per_dataset_ratios", {}).items():
            per_ds.setdefault(s, []).append(-pr["native_ratio"])
    res = {name: exact_spearman(np.log(params), vals, alternative="greater") for name, vals in metrics.items()}
    res_ds = {s: exact_spearman(np.log(params), vals, alternative="greater") for s, vals in per_ds.items() if len(vals) == len(order)}
    dtypes = {v: scale_runs[v].get("dtype") for v in order}
    return {"order": order, "params": params, "metrics": metrics, "spearman_exact": res, "per_dataset_top10": res_ds,
            "dtypes": dtypes, "min_attainable_p_one_sided": 1.0 / 24.0}


# =====================================================================================================
# H4 — SAEs
# =====================================================================================================
def h4_reanalysis(sae: Dict[str, Any]) -> Dict[str, Any]:
    """Sign test + Wilcoxon on native-vs-SAE steering specificity (both selections), plus SAE training health."""
    out: Dict[str, Any] = {"train_config": sae.get("train_config")}
    health = {}
    for L, blk in sae["sae"].items():
        rows = []
        for sr in blk["seed_runs"]:
            a, t = sr["audit"], sr["train"]
            n_alive = int(round((1.0 - float(a["dead_latent_frac_test"])) * a["n_total_atoms"]))
            rows.append({"seed": sr["seed"], "val_fvu": t.get("val_fvu"), "dead_frac": a["dead_latent_frac_test"],
                         "n_alive": n_alive, "n_total": a["n_total_atoms"], "full_sae_ratio": a.get("full_sae_ratio"),
                         "n_near_copy_gt08": a.get("n_near_copy_atoms_gt_08"), "mean_max_cos_active": a.get("mean_max_cos_active")})
        health[L] = rows
    out["sae_health"] = health
    for key in ("gradient_steering_head_to_head", "steering_head_to_head"):
        nat, sae_s, pairs = [], [], []
        for L, blk in sae["sae"].items():
            h2h = blk["seed_runs"][0]["head_to_head"][key]
            for obs, v in h2h.items():
                nat.append(float(v["native_specificity"]))
                sae_s.append(float(v["sae_specificity"]))
                pairs.append(f"{L}:{obs}")
        nat_a, sae_a = np.asarray(nat), np.asarray(sae_s)
        wins = int(np.sum(nat_a > sae_a))
        out[key] = {
            "n_pairs": len(nat),
            "native_wins": wins,
            "sign_test_p_one_sided": float(stats.binomtest(wins, len(nat), 0.5, alternative="greater").pvalue),
            "wilcoxon_p_one_sided": float(stats.wilcoxon(nat_a - sae_a, alternative="greater").pvalue),
            "mean_native_spec": float(nat_a.mean()),
            "mean_sae_spec": float(sae_a.mean()),
            "pairs": pairs,
        }
    return out


# =====================================================================================================
# H5 — rules and recovery
# =====================================================================================================
def h5_reanalysis(evalrec: Dict[str, Any]) -> Dict[str, Any]:
    """AUROC medians and recovery with/without zero-fill; relative size of single-neuron ablation damage."""
    out = {}
    for L, blk in evalrec["layers"].items():
        nat = blk["native_units"]
        rnd = blk["random_units"]
        intact = float(blk["intact_mse_mean"])

        def _rec(units, positive_only):
            return np.asarray([u["simulation_recovery"] for u in units if (u["has_positive_ablation_damage"] or not positive_only)], dtype=np.float64)

        out[L] = {
            "native_auroc_median": float(np.median([u["detection_auroc"] for u in nat])),
            "random_auroc_median": float(np.median([u["detection_auroc"] for u in rnd])),
            "native_recovery_median_zero_filled": float(np.median(_rec(nat, False))),
            "native_recovery_median_positive_damage_only": float(np.median(_rec(nat, True))) if len(_rec(nat, True)) else None,
            "random_recovery_median_positive_damage_only": float(np.median(_rec(rnd, True))) if len(_rec(rnd, True)) else None,
            "native_n_positive_damage": int(sum(u["has_positive_ablation_damage"] for u in nat)),
            "random_n_positive_damage": int(sum(u["has_positive_ablation_damage"] for u in rnd)),
            "n_units": len(nat),
            "native_damage_rel_intact_median": float(np.median([u["ablation_damage_mse"] for u in nat]) / intact),
            "recovery_clip_value_count": int(sum(abs(u["simulation_recovery"] - 1.5) < 1e-9 for u in nat)),
        }
        # The 40 "native" units mix 20 top-correlated and 20 random native units (selection bias). The preregistered
        # comparison is better read on the unbiased rand20 subset, which run1_eval_recovery already summarizes.
        unb = blk.get("summary", {}).get("unbiased_rand_subset")
        if unb:
            out[L].update({
                "unbiased_native_auroc_median": float(unb["native_auroc_median_ci"]["median"]),
                "unbiased_random_auroc_median": float(unb["random_auroc_median_ci"]["median"]),
                "unbiased_auroc_mwu_p": float(unb["stat_auroc_native_gt_random"]["p_value"]),
                "unbiased_n_native": int(unb["n_native"]),
            })
    return out


# =====================================================================================================
# H6 — literal preregistration vs amended (as published) flags
# =====================================================================================================
def h6_literal_vs_amended(steer: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute literal C1-C5 for each frozen candidate from the stored control draws (Holm family = 21)."""
    rows = steer["verified_neurons"]
    p_neur = [r["vs_random_neurons"]["p_value"] for r in rows]
    p_dir = [r["vs_random_directions"]["p_value"] for r in rows]
    p_patch = [r["counterfactual_patch_vs_random"]["p_value"] for r in rows]
    adj_n, adj_d, adj_p = holm_bonferroni(p_neur), holm_bonferroni(p_dir), holm_bonferroni(p_patch)
    out = []
    for i, r in enumerate(rows):
        t = float(r["operating_target_shift"])
        dn = _glass(t, r["random_neuron_shifts"])
        dd = _glass(t, r["random_direction_shifts"])
        m_n, m_d = r["vs_random_neurons"]["m"], r["vs_random_directions"]["m"]
        c1 = bool(abs(r["monotonicity_spearman_rho"]) >= 0.85 and r["monotonicity_p_value"] < 0.01)
        c2 = bool(adj_n[i] < 0.001 and adj_d[i] < 0.001 and dn > 1.5 and dd > 1.5)
        c3 = bool(r["operating_specificity_ratio"] > r["control_specificity_p95"] and r["rollout_finite"] and r["rollout_bounded"])
        c4 = bool(r["localized_patch_energy_frac"] > 0.60)
        c5 = bool(r["mean_ablation_signed_shift"] > 0.0 or adj_p[i] < 0.01)
        crit = r.get("criteria", {})
        out.append({
            "unit": f"L{r['layer']} N{r['neuron']}", "layer": r["layer"], "neuron": r["neuron"], "target": r["target_observable"],
            "m_neurons": m_n, "m_directions": m_d,
            "min_attainable_p_adj_c2": float(min(1.0, len(rows) / (min(m_n, m_d) + 1))),
            "p_adj_neurons": float(adj_n[i]), "p_adj_directions": float(adj_d[i]), "p_adj_patch": float(adj_p[i]),
            "p_adj_ablation_as_stored": r["mean_ablation_vs_random"].get("p_adj_holm"),
            "glass_delta_neurons": dn, "glass_delta_directions": dd,
            "locality": r["localized_patch_energy_frac"], "final_layer_trivial": bool(r["is_final_layer_trivial_locality"]),
            "patch_shift": r["counterfactual_patch_shift"], "ablation_signed_shift": r["mean_ablation_signed_shift"],
            "literal": {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "passes": bool(c1 and c2 and c3 and c4 and c5)},
            "amended_as_published": {k: crit.get(k) for k in ("c1_monotonic", "c2_vs_controls", "c3_spec_and_rollout", "c4_spatial_locality",
                                                             "c5_necessity_or_patch", "passes_all_h6", "passes_h6_broadcast")},
        })
    return {
        "candidates": out,
        "n_literal_pass": sum(c["literal"]["passes"] for c in out),
        "n_amended_pass_all": sum(bool(c["amended_as_published"]["passes_all_h6"]) for c in out),
        "n_amended_broadcast": sum(bool(c["amended_as_published"]["passes_h6_broadcast"]) and not bool(c["amended_as_published"]["passes_all_h6"]) for c in out),
        "literal_c2_attainable_for_any": any(c["min_attainable_p_adj_c2"] < 0.001 for c in out),
    }


def _glass(target: float, controls: Sequence[float]) -> float:
    a = np.abs(np.asarray(controls, dtype=np.float64))
    sd = float(a.std(ddof=1))
    return float((abs(target) - a.mean()) / sd) if sd > 0 else float("inf")


# =====================================================================================================
# Entry point
# =====================================================================================================
def run_audit_reanalysis(results_dir: Path, variant: str = "XL", n_boot: int = 10_000, logger: Optional[Any] = None) -> Dict[str, Any]:
    """Run every offline re-analysis that has an input file and write `results/audit_reanalysis_<variant>.json`."""
    def _load(name: str) -> Optional[Dict[str, Any]]:
        p = results_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    out: Dict[str, Any] = {"variant": variant, "label": "[Audit / Post-Hoc] re-analysis of stored 2026-12-05 results",
                           "addendum": "reports/preregistration-addendum-2026-12-06.md"}
    if (s := _load(f"run1_sparsity_{variant}.json")) is not None:
        out["sparsity"] = sparsity_reanalysis(s, n_boot)
    if (r := _load(f"run1_rotation_{variant}.json")) is not None:
        out["h2b"] = h2b_reanalysis(r)
    scale = {v: d for v in ("S", "M", "L", "XL") if (d := _load(f"run2_scale_{v}.json")) is not None}
    if len(scale) == 4:
        out["h3c"] = h3c_reanalysis(scale)
    if (a := _load(f"run3_sae_probes_{variant}.json")) is not None:
        out["h4"] = h4_reanalysis(a)
    if (e := _load(f"run1_eval_recovery_{variant}.json")) is not None:
        out["h5"] = h5_reanalysis(e)
    if (st := _load(f"run1_steering_verified_{variant}.json")) is not None:
        out["h6"] = h6_literal_vs_amended(st)
    path = results_dir / f"audit_reanalysis_{variant}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)
    if logger is not None:
        logger.info("Wrote %s", path)
    return out
