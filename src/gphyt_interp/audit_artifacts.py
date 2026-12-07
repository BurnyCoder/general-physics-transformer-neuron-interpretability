"""Audit (2026-12-06) artifacts: LaTeX macros, a literal-vs-amended verdict scoreboard, and audit figures.

Global context:
    `scripts/generate_artifacts.py` calls these functions, so every audit number in the paper, README and site
    comes from a results file. The inputs are:
      * results/audit_reanalysis_XL.json: offline literal-preregistration re-analysis (post hoc, same data).
      * results/run5_h6_replication_XL.json + results/run5_h6_replication/*: the CONFIRMATORY H6 replication
        on fresh trajectories (reports/preregistration-addendum-2026-12-06.md §2).
      * results/audit_controls_XL.json and results/run4_recovery_finetune_S*.json: post-hoc Run-4 controls.
    Missing inputs are skipped, so the generator still runs while the GPU jobs are in progress.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

DS_LABEL = {"rayleigh_benard": "RB", "shear_flow": "SF", "euler_multi_quadrants_openBC": "Euler", "turbulent_radiative_layer_2D": "TRL"}
DS_COLOR = {"rayleigh_benard": "#0284c7", "shear_flow": "#7c3aed", "euler_multi_quadrants_openBC": "#f59e0b", "turbulent_radiative_layer_2D": "#e11d48"}
NUM_WORD = {1: "One", 2: "Two", 5: "Five", 8: "Eight", 10: "Ten", 20: "Twenty", 50: "Fifty"}
UNIT_WORD = {(31, 213): "NThreeOneTwoOneThree", (31, 445): "NThreeOneFourFourFive", (26, 3317): "NTwoSixThreeThreeOneSeven",
             (26, 886): "NTwoSixEightEightSix", (26, 3787): "NTwoSixThreeSevenEightSeven", (9, 4765): "NNineFourSevenSixFive",
             (9, 1899): "NNineOneEightNineNine"}


def _m(name: str, value: Any) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _p(p: float) -> str:
    """Format a p-value for plain text (Markdown): scientific below 1e-3."""
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def _sci_tex(s: str) -> str:
    r"""Rewrite plain 'd.dde-0n' numbers as LaTeX '\ensuremath{d.dd\times10^{-n}}' (valid in text and math mode)."""
    return re.sub(r"(\d\.\d+)e-0*(\d+)", lambda m: rf"\ensuremath{{{m.group(1)}\times10^{{-{m.group(2)}}}}}", s)


def sci_macro_value(macro: str) -> str:
    r"""Rewrite '\newcommand{\X}{1.6e-06}' (value entirely in e-notation) as '\newcommand{\X}{\ensuremath{1.6\times10^{-6}}}'."""
    m = re.fullmatch(r"(\\newcommand\{\\\w+\})\{(\d\.\d+e-\d+)\}", macro)
    return f"{m.group(1)}{{{_sci_tex(m.group(2))}}}" if m else macro


def _pt(p: float) -> str:
    r"""Format a p-value for LaTeX: 2.67e-05 -> \ensuremath{2.67\times10^{-5}} (a bare '2.67e-05' in math mode prints 'e - 05')."""
    return _sci_tex(_p(p))


# Wording of the three verdicts pre-specified in preregistration-addendum-2026-12-06.md section 2.3.
VERDICT_LABEL = {"confirmed": "confirmed", "falsified": "falsified",
                 "confirmed_trivial_locality_only": "confirmed only with the trivial-locality caveat, for layer-31 units only"}


def verdict_label(rep: Dict[str, Any]) -> str:
    """Human-readable family verdict of the confirmatory replication (addendum section 2.3 wording)."""
    v = rep["confirmatory"]["family"]["verdict"]
    return VERDICT_LABEL.get(v, v.replace("_", " "))


def _crit(r: Dict[str, Any], key: str) -> bool:
    """Amended-validator flag of one exploratory record (flags live under r['criteria'])."""
    return bool(r.get("criteria", r).get(key))


def _k_row(audit: Dict[str, Any], k: float, horizon: str = "step1") -> Dict[str, Any]:
    return next(r for r in audit["sparsity"][horizon] if abs(r["k_fraction"] - k) < 1e-9)


# ------------------------------------------------------------------------------------------------------------------
# Macros
# ------------------------------------------------------------------------------------------------------------------
def audit_macros(audit: Optional[Dict[str, Any]], replication: Optional[Dict[str, Any]] = None,
                 controls: Optional[Dict[str, Any]] = None, ft_runs: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """All audit macros (prefix `Audit`, `Rep`, `Ctrl`, `FTSeeds`) from results files."""
    out: List[str] = []
    if audit:
        r20 = _k_row(audit, 0.20)
        nat = r20["native"]
        pops = nat["populations"]
        idv = [v for k, v in nat["per_trajectory"].items() if k.split(":")[0] in ("rayleigh_benard", "shear_flow")]
        ntv = [v for k, v in nat["per_trajectory"].items() if not k.startswith("turbulent")]
        out += [
            _m("AuditHOnePooled", f"{nat['pooled_ratio_of_means']:.3f}"),
            _m("AuditHOneMedianAll", f"{nat['median']['estimate']:.2f}"),
            _m("AuditHOneMedianAllLo", f"{nat['median']['ci_low']:.2f}"),
            _m("AuditHOneMedianAllHi", f"{nat['median']['ci_high']:.2f}"),
            _m("AuditHOneGeomeanAll", f"{nat['geomean']['estimate']:.2f}"),
            _m("AuditHOneGeomeanAllLo", f"{nat['geomean']['ci_low']:.2f}"),
            _m("AuditHOneGeomeanAllHi", f"{nat['geomean']['ci_high']:.2f}"),
            _m("AuditHOneMedianID", f"{pops['in_distribution']['median']:.1f}"),
            _m("AuditHOneNID", pops["in_distribution"]["n"]),
            _m("AuditHOneMedianNonTRL", f"{pops['non_trl']['median']:.2f}"),
            _m("AuditHOneNNonTRL", pops["non_trl"]["n"]),
            _m("AuditHOneMinID", f"{min(idv):.2f}"),
            _m("AuditHOneIDAboveTwo", sum(v > 2.0 for v in idv)),
            _m("AuditHOneNonTRLAboveTwo", sum(v > 2.0 for v in ntv)),
            _m("AuditHOneTRLDenomPct", f"{100 * nat['denominator_share']['turbulent_radiative_layer_2D']:.1f}"),
            _m("AuditHOneNTraj", nat["median"]["n"]),
            _m("AuditNatVsPCABetter", r20["native_vs_pca"]["n_better"]),
            _m("AuditNatVsPCAP", _pt(r20["native_vs_pca"]["p"])),
            _m("AuditNatVsRandPAdj", _pt(r20["native_vs_random_k"]["p_adj_holm_across_k"])),
            _m("AuditPCABetterDatasets", sum(bool(v) for v in r20["pca_better_than_native_per_dataset"].values())),
        ]
        for ds, lbl in DS_LABEL.items():
            out.append(_m(f"AuditHOnePooled{lbl}", f"{nat['per_dataset_pooled'][ds]:.2f}"))
            out.append(_m(f"AuditHOneMedian{lbl}", f"{nat['per_dataset_median'][ds]:.2f}"))
        for row in audit["sparsity"]["step1"]:
            pct = int(round(100 * row["k_fraction"]))
            if pct in NUM_WORD:
                w = NUM_WORD[pct]
                out.append(_m(f"AuditCompWins{w}", row["native_vs_complement"]["n_better"]))
                out.append(_m(f"AuditMedianNat{w}", f"{row['native']['median']['estimate']:.2f}"))
                out.append(_m(f"AuditMedianPCA{w}", f"{row['pca']['median']['estimate']:.2f}"))
        if audit["sparsity"].get("rollout10"):
            n10 = _k_row(audit, 0.20, "rollout10")["native"]
            out += [_m("AuditRollTenPooled", f"{n10['pooled_ratio_of_means']:.3f}"), _m("AuditRollTenMedian", f"{n10['median']['estimate']:.2f}"),
                    _m("AuditRollTenMedianID", f"{n10['populations']['in_distribution']['median']:.1f}")]
        h2 = audit["h2b"]["layers"]
        out.append(_m("AuditHTwoNull", f"{h2['L6']['null_mean_cos']:.4f}"))
        out.append(_m("AuditHTwoNullSd", f"{h2['L6']['null_std_cos']:.4f}"))
        out.append(_m("AuditHTwoP", _pt(h2["L6"]["p_monte_carlo"])))
        out.append(_m("AuditHTwoPHolm", _pt(h2["L6"]["p_adj_holm_3_layers"])))
        out.append(_m("AuditHTwoNNull", h2["L6"]["n_null"]))
        out.append(_m("AuditHTwoDim", h2["L6"]["subspace_dim"]))
        for lk, lw in (("L6", "LSix"), ("L16", "LSixteen"), ("L27", "LTwentySeven")):
            out.append(_m(f"AuditHTwo{lw}Cos", f"{h2[lk]['recovery_cos']:.4f}"))
            out.append(_m(f"AuditHTwo{lw}Z", f"{h2[lk]['z_vs_null']:.1f}"))
        h3 = audit["h3c"]
        sx = h3["spearman_exact"]
        out += [_m("AuditHThreeCP", f"{sx['neg_native_ratio_top10']['p_exact']:.4f}"),
                _m("AuditHThreeCCorrRho", f"{sx['native_mean_abs_corr']['rho']:+.1f}"),
                _m("AuditHThreeCCorrP", f"{sx['native_mean_abs_corr']['p_exact']:.3f}"),
                _m("AuditHThreeCRBRho", f"{h3['per_dataset_top10']['rayleigh_benard']['rho']:+.1f}"),
                _m("AuditHThreeCRBP", f"{h3['per_dataset_top10']['rayleigh_benard']['p_exact']:.3f}"),
                _m("AuditHThreeCSFRho", f"{h3['per_dataset_top10']['shear_flow']['rho']:+.1f}"),
                _m("AuditHThreeCSFP", f"{h3['per_dataset_top10']['shear_flow']['p_exact']:.3f}")]
        if "random_mean_abs_spearman" in sx:  # preregistered Spearman selectivity + post-hoc random-direction control
            mt = h3["metrics"]
            out += [_m("AuditHThreeCSpearRho", f"{sx['native_mean_abs_spearman']['rho']:+.0f}"),
                    _m("AuditHThreeCSpearP", f"{sx['native_mean_abs_spearman']['p_exact']:.4f}"),
                    _m("AuditHThreeCSpearS", f"{mt['native_mean_abs_spearman'][0]:.3f}"),
                    _m("AuditHThreeCSpearXL", f"{mt['native_mean_abs_spearman'][-1]:.3f}"),
                    _m("AuditHThreeCRandSpearS", f"{mt['random_mean_abs_spearman'][0]:.3f}"),
                    _m("AuditHThreeCRandSpearXL", f"{mt['random_mean_abs_spearman'][-1]:.3f}"),
                    _m("AuditHThreeCRandSpearRho", f"{sx['random_mean_abs_spearman']['rho']:+.0f}"),
                    _m("AuditHThreeCDiffSpearRho", f"{sx['native_minus_random_mean_abs_spearman']['rho']:+.1f}"),
                    _m("AuditHThreeCDiffSpearP", f"{sx['native_minus_random_mean_abs_spearman']['p_exact']:.3f}")]
        h4 = audit["h4"]
        g, c = h4["gradient_steering_head_to_head"], h4["steering_head_to_head"]
        health = [s for lk in h4["sae_health"] for s in h4["sae_health"][lk]]
        out += [_m("AuditSAEGradWins", g["native_wins"]), _m("AuditSAEPairs", g["n_pairs"]),
                _m("AuditSAEGradSignP", f"{g['sign_test_p_one_sided']:.3f}"), _m("AuditSAEGradWilP", f"{g['wilcoxon_p_one_sided']:.4f}"),
                _m("AuditSAEGradNatSpec", f"{g['mean_native_spec']:.2f}"), _m("AuditSAEGradSAESpec", f"{g['mean_sae_spec']:.2f}"),
                _m("AuditSAECorrWins", c["native_wins"]), _m("AuditSAECorrSignP", f"{c['sign_test_p_one_sided']:.3f}"),
                _m("AuditSAECorrWilP", f"{c['wilcoxon_p_one_sided']:.3f}"),
                _m("AuditSAECorrNatSpec", f"{c['mean_native_spec']:.2f}"), _m("AuditSAECorrSAESpec", f"{c['mean_sae_spec']:.2f}"),
                _m("AuditSAEDeadMin", f"{100 * min(s['dead_frac'] for s in health):.1f}"),
                _m("AuditSAEDeadMax", f"{100 * max(s['dead_frac'] for s in health):.1f}"),
                _m("AuditSAEAliveMin", f"{min(s['n_alive'] for s in health):,}"),
                _m("AuditSAEAliveMax", f"{max(s['n_alive'] for s in health):,}"),
                _m("AuditSAETokens", f"{h4['train_config']['max_train_tokens']:,}")]
        for lk, lw in (("L6", "LSix"), ("L16", "LSixteen"), ("L27", "LTwentySeven")):
            h5 = audit["h5"][lk]
            out += [_m(f"AuditHFive{lw}NatAUROC", f"{h5['native_auroc_median']:.3f}"), _m(f"AuditHFive{lw}RndAUROC", f"{h5['random_auroc_median']:.3f}"),
                    _m(f"AuditHFive{lw}PosRec", f"{h5['native_recovery_median_positive_damage_only']:.2f}"),
                    _m(f"AuditHFive{lw}RndPosRec", f"{h5['random_recovery_median_positive_damage_only']:.2f}"),
                    _m(f"AuditHFive{lw}NPos", h5["native_n_positive_damage"]), _m(f"AuditHFive{lw}N", h5["n_units"]),
                    _m(f"AuditHFive{lw}Clipped", h5["recovery_clip_value_count"])]
            if "unbiased_native_auroc_median" in h5:  # rand20 subset (no top-correlated units)
                out += [_m(f"AuditHFive{lw}UnbAUROC", f"{h5['unbiased_native_auroc_median']:.2f}"),
                        _m(f"AuditHFive{lw}UnbRndAUROC", f"{h5['unbiased_random_auroc_median']:.2f}")]
        h6 = audit["h6"]
        out += [_m("AuditHSixLiteralPass", h6["n_literal_pass"]), _m("AuditHSixCandidates", len(h6["candidates"])),
                _m("AuditHSixAmendedPass", h6["n_amended_pass_all"]), _m("AuditHSixAmendedBcast", h6["n_amended_broadcast"]),
                _m("AuditHSixMinAttainP", f"{min(c['min_attainable_p_adj_c2'] for c in h6['candidates']):.3f}")]
        for c in h6["candidates"]:  # unrounded C4 locality of the headline units (60.0% in the steering table is 60.02%)
            if (c["layer"], c["neuron"]) in UNIT_WORD:
                out.append(_m(f"AuditHSixLoc{UNIT_WORD[(c['layer'], c['neuron'])]}", f"{100 * c['locality']:.2f}"))
    if replication:
        out += replication_macros(replication)
    if controls:
        out += controls_macros(controls)
    if ft_runs and len(ft_runs) > 1:  # with only the original seed 42 there is no seed spread to report; the paper's \ifdefined guard then stays off
        out += finetune_seed_macros(ft_runs)
    return out


def sae_bias_macros(sae_probes: Dict[str, Any]) -> List[str]:
    """H4 audit numbers computed from results/run3_sae_probes_XL.json (all 9 seed runs of L6/L16/L27).

    Replacement recovery = (whole-layer mean-ablation ratio - full-SAE ratio) / (ablation ratio - 1); with zero aligned
    atoms, `ablate_unique_keep_aligned` IS whole-layer mean ablation (flag `keep_aligned_is_full_mean_ablation`).
    Density ratio = live-latent SAE density / the all-latent density that the 'sparsity-matched' natives were matched to.
    """
    rec, dens = [], []
    for layer in sae_probes["sae"].values():
        for run in layer["seed_runs"]:
            a = run["audit"]
            if a.get("keep_aligned_is_full_mean_ablation"):
                abl, full = a["ablate_unique_keep_aligned_ratio"], a["full_sae_ratio"]
                rec.append((abl - full) / (abl - 1.0))
            dens.append(a["n_total_atoms"] / max(a["n_active_atoms"], 1))  # live density / all-latent density
    out = [_m("AuditSAEDensityRatioMin", f"{min(dens):.0f}"), _m("AuditSAEDensityRatioMax", f"{max(dens):.0f}")]
    if rec:
        out += [_m("AuditSAEReplRecMin", f"{100 * min(rec):.0f}"), _m("AuditSAEReplRecMax", f"{100 * max(rec):.0f}")]
    return out


def sae_health_lines(macros: Sequence[str]) -> List[str]:
    """Markdown bullets for the Hugging Face SAE card, reusing the exact values of the paper's H4 macros."""
    v = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", "\n".join(macros)))  # macro name -> value
    need = ("AuditSAETokens", "AuditSAEDeadMin", "AuditSAEDeadMax", "AuditSAEAliveMin", "AuditSAEAliveMax", "AuditSAEReplRecMin",
            "AuditSAEReplRecMax", "AuditSAEDensityRatioMin", "AuditSAEDensityRatioMax", "AuditSAEGradWins", "AuditSAEPairs",
            "AuditSAEGradSignP", "AuditSAECorrWins", "AuditSAECorrNatSpec", "AuditSAECorrSAESpec")
    if not all(k in v for k in need):
        return ["*SAE audit numbers unavailable (missing `results/run3_sae_probes_XL.json` or `results/audit_reanalysis_XL.json`).*"]
    return [
        f"- **Training budget:** {v['AuditSAETokens']} tokens per SAE, far below standard SAE budgets, so these SAEs are badly undertrained.",
        f"- **Dead latents:** {v['AuditSAEDeadMin']}–{v['AuditSAEDeadMax']}%; **live latents:** {v['AuditSAEAliveMin']}–{v['AuditSAEAliveMax']} per SAE, "
        "fewer than the layer's 5,120 native neurons.",
        f"- **Replacement fidelity:** swapping the layer for the full SAE recovers {v['AuditSAEReplRecMin']}–{v['AuditSAEReplRecMax']}% of the damage "
        "of whole-layer mean ablation (not \"near-lossless\").",
        f"- **Biased selectivity baseline:** the \"sparsity-matched\" natives were matched to the all-latent density, so they were "
        f"{v['AuditSAEDensityRatioMin']}–{v['AuditSAEDensityRatioMax']}× sparser than the live SAE latents.",
        f"- **Steering vs. native neurons:** gradient-selected natives win {v['AuditSAEGradWins']}/{v['AuditSAEPairs']} pairs "
        f"(one-sided sign test p = {v['AuditSAEGradSignP']}); correlation-selected natives win {v['AuditSAECorrWins']}/{v['AuditSAEPairs']} "
        f"(mean specificity {v['AuditSAECorrNatSpec']} native vs. {v['AuditSAECorrSAESpec']} SAE). **H4 is inconclusive.**",
    ]


def controls_lines(macros: Sequence[str]) -> List[str]:
    """README table of the post-hoc Run-4 controls (addendum section 3), reusing the exact values of the paper's macros."""
    v = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", "\n".join(macros)))  # macro name -> value
    if "CtrlImpRBRet" not in v or "CtrlPairClockRatio" not in v:
        return ["*Post-hoc controls not run yet (`--phase audit_controls` writes `results/audit_controls_XL.json`).*"]
    rows = [
        "| Control (post hoc) | Target | Null | Effect-size match | Reading |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| Impulse retention, RB ({v['CtrlImpRBNWin']} windows / {v['CtrlImpRBNTraj']} trajs) | {v['CtrlImpRBRet']} "
        f"(95% CI {v['CtrlImpRBRetLo']}–{v['CtrlImpRBRetHi']}) | {v['CtrlImpNControls']} norm-matched random neurons: median "
        f"{v['CtrlImpRBCtrlMed']}; target at {v['CtrlImpRBPct']}th pct | target step-1 shift {v['CtrlImpRBEffRatio']}× larger | not neuron-specific |",
        f"| Impulse retention, SF ({v['CtrlImpSFNWin']} windows / {v['CtrlImpSFNTraj']} trajs) | {v['CtrlImpSFRet']} (too few trajs for a CI) "
        f"| median {v['CtrlImpSFCtrlMed']}; target at {v['CtrlImpSFPct']}th pct | {v['CtrlImpSFEffRatio']}× larger | not neuron-specific |",
        f"| RB mean-u_y offset (true value 0) | step 1: {v['CtrlRBOffImpOne']}, step 10: {v['CtrlRBOffImpTen']} | unsteered step 10: "
        f"{v['CtrlRBOffBaseTen']} | — | wall constraint not enforced within 10 steps |",
        f"| Pair additivity, L9 clock pair | {v['CtrlPairClockRatio']} (95% CI {v['CtrlPairClockLo']}–{v['CtrlPairClockHi']}) | "
        f"{v['CtrlPairClockNNull']} random same-layer pairs: median {v['CtrlPairClockNullMed']} | target \\|Δa\\|+\\|Δb\\| "
        f"{v['CtrlPairClockEffRatio']}× larger | near-additive, slightly sub-additive; null cannot show it is special |",
        f"| Pair additivity, L26 vorticity pair | {v['CtrlPairVortRatio']} (95% CI {v['CtrlPairVortLo']}–{v['CtrlPairVortHi']}) | "
        f"median {v['CtrlPairVortNullMed']} | {v['CtrlPairVortEffRatio']}× larger | additive; null cannot show it is special |",
    ]
    if "FTSeedsN" in v:
        rows.append(f"| Top-10% recovery fine-tune (`GPhyT-S`), seeds {v['FTSeedsList']} | 10-step ratio {v['FTSeedsPostTenMean']} ± "
                    f"{v['FTSeedsPostTenSd']} (mean ± SD) | before fine-tuning: {v['FTSeedsPreTenMean']} | — | robust to the fine-tuning seed |")
    return rows


def clean_rerun_lines(macros: Sequence[str]) -> List[str]:
    """README bullets for the clean Run-1 re-run (run1_consistency), reusing the exact values of the paper's Clean* macros."""
    v = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", "\n".join(macros)))  # macro name -> value
    if "CleanOneIntactRel" not in v or "CleanHOneDevIDMedian" not in v:
        return ["*Clean re-run not compared yet (`--phase run1_consistency --results-subdir run1_clean_rerun`).*"]
    rows = [
        f"- **Provenance: the stored numbers reproduce exactly.** Same trajectory sets as the stored run: {v['CleanOneSameTraj']}; intact NMSE "
        f"{v['CleanOneIntactRel']}%; every non-PCA sparsity ratio within {v['CleanOneMaxRelExPCA']}% (1-step) and "
        f"{v['CleanTenMaxRelExPCA']}% (10-step); rotation, census, subcircuit and rule-recovery files within "
        f"{v.get('CleanRotFileMaxRel', 'n/a')}%, {v.get('CleanCensusFileMaxRel', 'n/a')}%, {v.get('CleanSubFileMaxRel', 'n/a')}% and "
        f"{v.get('CleanRecFileMaxRel', 'n/a')}% over every shared number; census arrays {v.get('CleanCensusNpzIdentical', 'n/a')}. "
        "Only PCA and the weak-band thresholds change, by design (fitted on 8,192 instead of 2,048 Discovery tokens).",
        f"- **H1 on the preregistered per-channel NMSE (Top-20%, 1-step), developed windows (t0 > 0):** pooled "
        f"{v['CleanHOneDevPooled']}×, median {v['CleanHOneDevMedian']}× (95% CI {v['CleanHOneDevMedianLo']}–{v['CleanHOneDevMedianHi']}), "
        f"in-distribution median {v['CleanHOneDevIDMedian']}× with {v['CleanHOneDevIDNGtTwo']}/{v['CleanHOneDevIDN']} ID trajectories above "
        f"the 2.0× bound (smallest {v['CleanHOneDevIDMin']}×), TRL median {v['CleanHOneDevTRLMedian']}×. With all windows the ID median is "
        f"{v['CleanHOneAllIDMedian']}×, inflated by quiescent t0 = 0 windows. **H1 stays falsified in-distribution on the preregistered metric.**",
        f"- **Preregistered |a| ranking** makes sparsification worse: Top-20% 1-step pooled field ratio {v.get('CleanOneNatAbsFieldTwenty', 'n/a')}× "
        f"vs. {v['CleanOneNatNewTwenty']}× with |a − ā|.",
        f"- **Full-rank PCA:** native beats it on {v.get('CleanOneNatBeatsPCATen', 'n/a')} trajectories at K = 10% and "
        f"{v.get('CleanOneNatBeatsPCATwenty', 'n/a')} at K = 20%, so the PCA counter-evidence is stronger.",
        f"- **10-step reference metric (final step):** Top-10% native {v.get('CleanTenFinalNatTen', 'n/a')}×, Orth-Q "
        f"{v.get('CleanTenFinalQTen', 'n/a')}×, PCA {v.get('CleanTenFinalPCATen', 'n/a')}×.",
    ]
    if "CleanOneFloorQ" in v:
        rows.append(f"- **Rotation round-trip floor (K = 100%):** identity {v['CleanOneFloorIdentity']} / Haar Q {v['CleanOneFloorQ']} (1-step), "
                    f"{v['CleanTenFloorIdentity']} / {v['CleanTenFloorQ']} (10-step); single trajectories up to {v['CleanOneFloorQMaxTraj']}% "
                    f"(1-step) and {v['CleanTenFloorQMaxTraj']}% (10-step). bf16 round-off does not explain native's advantage over random rotations.")
    return rows


def replication_macros(rep: Dict[str, Any]) -> List[str]:
    conf = rep["confirmatory"]
    fam = conf["family"]
    out = [_m("RepVerdict", verdict_label(rep)), _m("RepNLiteral", fam["n_replicating_literal"]),
           _m("RepNStrict", fam["n_replicating_strict"]), _m("RepNUnits", len(conf["units"])),
           _m("RepNWindows", rep["provenance"]["n_windows"]), _m("RepNTraj", rep["provenance"]["n_trajectories"]),
           _m("RepNDirections", rep["constants"]["n_directions"]), _m("RepNCFive", rep["constants"]["n_c5_controls"])]
    amended = rep.get("exploratory_amended") or []
    if amended:  # Exploratory: the 2026-12-05 (amended) validator re-run on the same fresh windows, M = 100.
        out += [_m("RepAmendedN", len(amended)), _m("RepAmendedPass", sum(_crit(r, "passes_all_h6") for r in amended)),
                _m("RepAmendedBcast", sum(_crit(r, "passes_h6_broadcast") and not _crit(r, "passes_all_h6") for r in amended)),
                _m("RepAmendedPassUnits", ", ".join(f"L{r['layer']} N{r['neuron']}" for r in amended if _crit(r, "passes_all_h6")) or "none"),
                _m("RepAmendedBcastUnits", ", ".join(f"L{r['layer']} N{r['neuron']}" for r in amended
                                                     if _crit(r, "passes_h6_broadcast") and not _crit(r, "passes_all_h6")) or "none")]
    # Arms that hit the Besag-Clifford futility stop (their Wilcoxon / Glass statistics use the controls drawn so far).
    stopped = [f"{u['unit']} ({arm})" for u in conf["units"] for arm in ("neurons", "directions") if u[arm]["stopped_early"]]
    out.append(_m("RepStoppedArms", ", ".join(stopped) or "none"))
    out.append(_m("RepWallHours", f"{rep.get('wall_clock_hours', float('nan')):.1f}"))  # final (resumed) process only
    # Family-wide C2 ranges (random-neuron arm) and the number of units passing each criterion.
    glass = [u["neurons"]["glass_delta"] for u in conf["units"]]
    out += [_m("RepGlassNeurMin", f"{min(glass):.1f}"), _m("RepGlassNeurMax", f"{max(glass):.1f}"),
            _m("RepPAdjWilNeurMax", _pt(max(u["p_adj_neur_wil"] for u in conf["units"])))]
    for c, word in (("c1", "COne"), ("c2", "CTwo"), ("c3", "CThree"), ("c4", "CFour"), ("c5", "CFive")):
        out.append(_m(f"RepNPass{word}", sum(bool(u[c]["pass"]) for u in conf["units"])))
    for u in conf["units"]:
        w = UNIT_WORD.get((u["layer"], u["neuron"]))
        if not w:
            continue
        out += [_m(f"Rep{w}PNeur", _pt(u["neurons"]["p"])), _m(f"Rep{w}PDir", _pt(u["directions"]["p"])),
                _m(f"Rep{w}ExcNeur", u["neurons"]["exceedances"]), _m(f"Rep{w}NNeur", f"{u['neurons']['n']:,}"),
                _m(f"Rep{w}GlassNeur", f"{u['neurons']['glass_delta']:.1f}"), _m(f"Rep{w}PAdjWil", _pt(u["p_adj_neur_wil"])),
                _m(f"Rep{w}Loc", f"{u['c4']['locality_mean']:.3f}"), _m(f"Rep{w}Lit", "pass" if u["replicates_literal"] else "fail"),
                _m(f"Rep{w}PAdjAbl", _pt(u["p_adj_abl"])), _m(f"Rep{w}PAdjPatch", _pt(u["p_adj_patch"])),
                _m(f"Rep{w}AblDir", "yes" if u["c5_ablation"]["directional"] else "no"), _m(f"Rep{w}CFive", "pass" if u["c5"]["pass"] else "fail"),
                _m(f"Rep{w}WilPos", u["neurons"]["wilcoxon_q95"]["n_positive"])]
    return out


def controls_macros(ctrl: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for ds, lbl in (("rayleigh_benard", "RB"), ("shear_flow", "SF")):
        rec = ctrl["impulse"]["by_dataset"].get(ds)
        if not rec:
            continue
        t = rec["target_retention"]
        out += [_m(f"CtrlImp{lbl}Ret", f"{t['estimate']:.2f}"), _m(f"CtrlImp{lbl}RetLo", f"{t['ci95_lo']:.2f}"),
                _m(f"CtrlImp{lbl}RetHi", f"{t['ci95_hi']:.2f}"), _m(f"CtrlImp{lbl}CtrlMed", f"{rec['control_retention_median']:.2f}"),
                _m(f"CtrlImp{lbl}Pct", f"{100 * rec['target_retention_percentile_in_controls']:.0f}"), _m(f"CtrlImp{lbl}NWin", rec["n_windows"]),
                _m(f"CtrlImp{lbl}NTraj", rec["n_trajectories"]),
                # Effect-size mismatch: how much larger the target's step-1 shift is than the median random impulse's.
                _m(f"CtrlImp{lbl}EffRatio", f"{rec['target_step1_shift_mean_abs'] / max(rec['control_step1_shift_mean_abs_median'], 1e-30):.0f}")]
        if "rb_mean_uy_offset_over_true_rms" in rec:
            o = rec["rb_mean_uy_offset_over_true_rms"]
            out += [_m("CtrlRBOffBaseTen", f"{o['base_step10']:.3f}"), _m("CtrlRBOffImpOne", f"{o['impulse_step1']:.3f}"),
                    _m("CtrlRBOffImpTen", f"{o['impulse_step10']:.3f}")]
    out.append(_m("CtrlImpNControls", len(ctrl["impulse"]["control_ids"])))
    for p in ctrl["pair_additivity"]:
        w = "Clock" if p["layer"] == 9 else "Vort"
        out += [_m(f"CtrlPair{w}Ratio", f"{p['ratio']:.3f}"), _m(f"CtrlPair{w}Lo", f"{p['ratio_ci95'][0]:.3f}"),
                _m(f"CtrlPair{w}Hi", f"{p['ratio_ci95'][1]:.3f}"), _m(f"CtrlPair{w}NullMed", f"{p['null_ratio_median']:.3f}"),
                _m(f"CtrlPair{w}Pct", f"{100 * p['target_interaction_percentile_in_null']:.0f}"), _m(f"CtrlPair{w}NNull", len(p["null"]))]
        # Effect-size mismatch of the random-pair null: |a|+|b| of the target pair over the null median, and the
        # ABSOLUTE (unnormalized) interaction |mean(ab - a - b)| of the target vs the null median.
        size = lambda r: abs(r["shift_a"]) + abs(r["shift_b"])  # noqa: E731
        null_size = float(np.median([size(n) for n in p["null"]]))
        null_abs = float(np.median([n["interaction"] * size(n) for n in p["null"]]))
        out += [_m(f"CtrlPair{w}EffRatio", f"{size(p) / max(null_size, 1e-30):.0f}"),
                _m(f"CtrlPair{w}AbsIntRatio", f"{p['interaction'] * size(p) / max(null_abs, 1e-30):.2f}")]
    return out


def integrity_macros(res: Dict[str, Any]) -> List[str]:
    """Duplicate-trajectory check (`results/data_integrity.json`): trajectories checked and duplicate groups found."""
    return [_m("AuditDupNTraj", res["n_trajectories_total"]), _m("AuditDupNGroups", res["n_duplicate_groups"]),
            _m("AuditDupNSF", res["n_trajectories"].get("shear_flow", 0))]


def consistency_macros(cons: Dict[str, Any]) -> List[str]:
    """Clean Run-1 re-run vs the original files (`results/run1_clean_rerun/consistency_XL.json`, run1_consistency.py)."""
    out: List[str] = []
    pct = lambda x: "n/a" if x is None else f"{100 * x:+.2f}"  # noqa: E731 - signed percent change new/old - 1
    for horizon, word in (("step1", "One"), ("rollout10", "Ten")):
        rec = cons.get("sparsity", {}).get(horizon)
        if not rec:
            continue
        out += [_m(f"Clean{word}SameTraj", "yes" if rec["same_trajectories"] else "no"),
                _m(f"Clean{word}IntactRel", pct(rec["intact_nmse"]["rel_diff"])),
                _m(f"Clean{word}MaxRelExPCA", f"{100 * (rec['max_abs_rel_diff_excluding_pca'] or 0):.2f}")]
        row20 = next((r for r in rec["rows"] if abs(r["k_fraction"] - 0.20) < 1e-9), None)
        if row20:
            out += [_m(f"Clean{word}NatOldTwenty", f"{row20['native_ratio']['old']:.3f}"), _m(f"Clean{word}NatNewTwenty", f"{row20['native_ratio']['new']:.3f}")]
            if row20["pca_ratio"]["new"] is not None:
                out += [_m(f"Clean{word}PCAOldTwenty", f"{row20['pca_ratio']['old']:.3f}"), _m(f"Clean{word}PCANewTwenty", f"{row20['pca_ratio']['new']:.3f}")]
        new = cons.get("sparsity_new_metrics", {}).get(horizon, {})
        n20 = next((r for r in new.get("rows", []) if abs(r["k_fraction"] - 0.20) < 1e-9), None)
        if n20:  # preregistered primary metric (per-channel NMSE), pooled ratio-of-means at Top-20 %
            for cond, cw in (("native", "Nat"), ("native_abs", "NatAbs"), ("orth_q", "Q"), ("pca", "PCA"), ("random_k", "Rand")):
                if cond in n20["per_channel_ratio"]:
                    out.append(_m(f"Clean{word}PerCh{cw}Twenty", f"{n20['per_channel_ratio'][cond]:.3f}"))
        for r in new.get("rows", []):  # final-step (reference) 10-step NMSE ratios at K = 10 % and 20 %
            kw = {0.10: "Ten", 0.20: "Twenty"}.get(round(r["k_fraction"], 2))
            if horizon == "rollout10" and kw and r.get("final_step_field_ratio"):
                for cond, cw in (("native", "Nat"), ("native_abs", "NatAbs"), ("orth_q", "Q"), ("pca", "PCA")):
                    if cond in r["final_step_field_ratio"]:
                        out.append(_m(f"CleanTenFinal{cw}{kw}", f"{r['final_step_field_ratio'][cond]:.3f}"))
            if kw and r.get("native_abs_ratio") is not None:  # preregistered |a| ranking, pooled field NMSE
                out.append(_m(f"Clean{word}NatAbsField{kw}", f"{r['native_abs_ratio']:.3f}"))
            if kw and r.get("n_native_better_than_pca") is not None:  # H2a vs the full-rank PCA basis
                out.append(_m(f"Clean{word}NatBeatsPCA{kw}", f"{r['n_native_better_than_pca']}/{r['n_trajectories']}"))
        fl = (cons.get("rotation_roundtrip_floor") or {}).get(horizon) or {}  # measured floor (run1_floor file)
        for key, fw in (("identity_k100_ratio", "Identity"), ("orth_q_seed101_k100_ratio", "Q")):
            if key in fl:
                out.append(_m(f"Clean{word}Floor{fw}", f"{fl[key]:.4f}"))
            if key.replace("ratio", "max_traj_rel_diff") in fl:  # largest single-trajectory deviation, percent
                out.append(_m(f"Clean{word}Floor{fw}MaxTraj", f"{100 * fl[key.replace('ratio', 'max_traj_rel_diff')]:.1f}"))
    # H1 on the preregistered primary metric (per-channel NMSE), Top-20 % 1-step, per trajectory (run1_consistency.h1_per_channel).
    h1 = cons.get("h1_per_channel") or {}
    for key, w in (("native/all_windows", "All"), ("native/developed_t0_gt_0", "Dev"),
                   ("native_abs/all_windows", "AbsAll"), ("native_abs/developed_t0_gt_0", "AbsDev")):
        rec = h1.get(key)
        if not rec:
            continue
        idp, trl = rec["populations"].get("in_distribution", {}), rec["populations"].get("trl", {})
        out += [_m(f"CleanHOne{w}Pooled", f"{rec['pooled_ratio_of_means']:.3f}"),
                _m(f"CleanHOne{w}Median", f"{rec['median']['estimate']:.2f}"),
                _m(f"CleanHOne{w}MedianLo", f"{rec['median']['ci_low']:.2f}"),
                _m(f"CleanHOne{w}MedianHi", f"{rec['median']['ci_high']:.2f}")]
        if idp:
            out += [_m(f"CleanHOne{w}IDMedian", f"{idp['median']:.2f}"), _m(f"CleanHOne{w}IDN", idp["n"]),
                    _m(f"CleanHOne{w}IDNGtTwo", idp["n_ratio_gt_2"]), _m(f"CleanHOne{w}IDMin", f"{idp['min_ratio']:.2f}")]
        if trl:
            out.append(_m(f"CleanHOne{w}TRLMedian", f"{trl['median']:.2f}"))
    if h1:
        out.append(_m("CleanHOneNDevTraj", h1["n_trajectories_developed"]))
    for horizon, word in (("step1", "One"), ("rollout10", "Ten")):  # weak-band thresholds move with the token sample
        rec = (cons.get("percentile_bands") or {}).get(horizon)
        if rec:
            out.append(_m(f"Clean{word}BandMaxRel", f"{100 * rec['max_abs_rel_diff']:.1f}"))
    if "census_npz_sha256_identical" in cons:
        out.append(_m("CleanCensusNpzIdentical", "byte-identical" if cons["census_npz_sha256_identical"] else "not byte-identical"))
    # Whole-file, leaf-by-leaf maximum relative difference over shared numeric keys (run1_consistency.max_shared_numeric_rel_diff).
    for name, w in (("rotation", "Rot"), ("census", "Census"), ("subcircuits", "Sub"), ("eval_recovery", "Rec")):
        rec = (cons.get("all_shared_numbers") or {}).get(name)
        if rec:
            out += [_m(f"Clean{w}FileMaxRel", f"{100 * rec['max_rel_diff']:.2f}"), _m(f"Clean{w}FileNCompared", f"{rec['n_compared']:,}")]
    rot = cons.get("rotation") or {}
    if rot:
        rel = [abs(v["mean_hungarian_cos"]["rel_diff"]) for v in rot.values() if v["mean_hungarian_cos"]["rel_diff"] is not None]
        out.append(_m("CleanRotMaxRel", f"{100 * max(rel):.2f}" if rel else "n/a"))
    cen = cons.get("census") or {}
    for key, cw in (("overall_native_spearman_ci", "NatSpear"), ("overall_random_spearman_ci", "RandSpear")):
        if key in cen:
            out += [_m(f"CleanCensus{cw}Old", f"{cen[key]['old']:.4f}"), _m(f"CleanCensus{cw}New", f"{cen[key]['new']:.4f}")]
    return out


def finetune_seed_macros(runs: List[Dict[str, Any]]) -> List[str]:
    keys = {"PreOne": "pre_ft_top10_step1_ratio", "PostOne": "post_ft_top10_step1_ratio", "PreTen": "pre_ft_top10_rollout10_ratio",
            "PostTen": "post_ft_top10_rollout10_ratio"}
    out = [_m("FTSeedsN", len(runs)), _m("FTSeedsList", ", ".join(str(r["seed"]) for r in runs))]
    for name, k in keys.items():
        v = np.array([r[k] for r in runs])
        out += [_m(f"FTSeeds{name}Mean", f"{v.mean():.3f}"), _m(f"FTSeeds{name}Sd", f"{v.std(ddof=1) if len(v) > 1 else 0.0:.3f}")]
    return out


# ------------------------------------------------------------------------------------------------------------------
# Scoreboard: preregistered literal verdict vs. the amended / published verdict, per hypothesis
# ------------------------------------------------------------------------------------------------------------------
def scoreboard_rows(audit: Dict[str, Any], replication: Optional[Dict[str, Any]]) -> List[Tuple[str, str, str, str, str]]:
    """(hypothesis, preregistered rule, literal verdict, verdict as published 2026-12-05, evidence type)."""
    nat = _k_row(audit, 0.20)["native"]
    pops = nat["populations"]
    h2 = audit["h2b"]["layers"]
    h3 = audit["h3c"]["spearman_exact"]["neg_native_ratio_top10"]
    h3s = audit["h3c"]["spearman_exact"].get("native_mean_abs_spearman")  # preregistered selectivity metric
    h3r = audit["h3c"]["spearman_exact"].get("random_mean_abs_spearman")  # post-hoc random-direction control
    h4g, h4c = audit["h4"]["gradient_steering_head_to_head"], audit["h4"]["steering_head_to_head"]
    h5 = audit["h5"]
    h6 = audit["h6"]
    rep_txt = "replication pending"
    if replication:
        fam = replication["confirmatory"]["family"]
        rep_txt = f"fresh-data replication: {verdict_label(replication)} ({fam['n_replicating_literal']}/{len(replication['confirmatory']['units'])} literal)"
    return [
        ("H1 functional sparsity", "Top-20% 1-step NMSE ≤ 2.0× intact and native beats Random-20%",
         f"Falsified in-distribution (median {pops['in_distribution']['median']:.1f}×, {pops['in_distribution']['n']}/{pops['in_distribution']['n']} ID trajs > 2×); "
         f"holds only on OOD TRL (median {pops['trl']['median']:.2f}×); aggregation-dependent overall",
         f"Confirmed (pooled {nat['pooled_ratio_of_means']:.3f}×; TRL = {100 * nat['denominator_share']['turbulent_radiative_layer_2D']:.1f}% of denominator)",
         "Causal ablation (mean-ablation)"),
        ("H2a privileged basis", "Native < 3 Haar Q and < PCA at K ∈ {5,10,20}%",
         f"Supported vs Q and Random-K; not vs PCA (native better on {_k_row(audit, 0.20)['native_vs_pca']['n_better']}/18 trajs at K=20%)",
         "Supported vs Q; PCA discussed", "Causal ablation"),
        ("H2b rotation recovery", "Optimized rotation recovers native basis better than random orthogonal, p < 0.001",
         f"Supported as written (cos {h2['L27']['recovery_cos']:.3f}–{h2['L6']['recovery_cos']:.3f} vs null {h2['L6']['null_mean_cos']:.3f}, p = {_p(h2['L6']['p_monte_carlo'])}); "
         f"deviations: SO({h2['L6']['subspace_dim']}) not SO(5120), weak null",
         "Falsified (post-hoc '0% axes > 0.8' rule)", "Optimization vs random null"),
        ("H3c cross-scale", "Spearman(log params, cleanliness) > 0",
         f"Weakly supported: ρ = {h3['rho']:+.0f} (n = 4, exact one-sided p = {h3['p_exact']:.4f}) for Top-10% tolerance"
         + (f" and for mean peak Spearman selectivity (ρ = {h3s['rho']:+.0f}); random directions show the same selectivity trend (ρ = {h3r['rho']:+.0f}, post hoc)"
            if h3s and h3r else "")
         + "; not monotone within RB/SF", "Confirmed (no p-value)", "Correlation across 4 models"),
        ("H4 SAE vs native", "SAEs win if <10% aligned AND ablations hurt more AND higher steering specificity (p_adj < 0.01)",
         f"Not met. Gradient-selected: native wins {h4g['native_wins']}/{h4g['n_pairs']} (sign p = {h4g['sign_test_p_one_sided']:.2f}); "
         f"correlation-selected: {h4c['native_wins']}/{h4c['n_pairs']} (SAE higher mean); SAEs badly undertrained; H4(ii) not run",
         "Natives win (gradient-selected only)", "Steering + ablation"),
        ("H5 rules/recovery", "Median AUROC > 0.70 and median recovery > 0.15, above random rules (p_adj < 0.01)",
         f"Not met. Median AUROC > 0.70 on all 40 units (L6/L16/L27: {'/'.join(format(h5[L]['native_auroc_median'], '.2f') for L in ('L6', 'L16', 'L27'))}), "
         f"but these include top-correlated units; on the unbiased rand20 subset "
         f"{'/'.join(format(h5[L].get('unbiased_native_auroc_median', float('nan')), '.2f') for L in ('L6', 'L16', 'L27'))} vs random "
         f"{'/'.join(format(h5[L].get('unbiased_random_auroc_median', float('nan')), '.2f') for L in ('L6', 'L16', 'L27'))} "
         f"(MWU p = {min(h5[L].get('unbiased_auroc_mwu_p', 1.0) for L in ('L6', 'L16', 'L27')):.2f}–"
         f"{max(h5[L].get('unbiased_auroc_mwu_p', 0.0) for L in ('L6', 'L16', 'L27')):.2f}); recovery not interpretable "
         f"(ablation damage ≈ noise; zero-filled median 0)", "Partially falsified (median recovery 0.000)", "Prediction + ablation"),
        ("H6 single-neuron steering", "All of C1–C5 incl. C2 Holm p_adj < 0.001 & Cohen's d > 1.5, C4 > 60%, C5 p_adj < 0.01",
         f"{h6['n_literal_pass']}/{len(h6['candidates'])} pass (C2 unattainable with M = 30–100); {rep_txt}",
         f"Confirmed ({h6['n_amended_pass_all']} pass + {h6['n_amended_broadcast']} 'broadcast', amended post hoc)", "Steering vs random controls"),
    ]


def inject_generated_blocks(path: Path, blocks: Dict[str, List[str]]) -> bool:
    """Replace the text between '<!-- BEGIN GENERATED:name -->' and '<!-- END GENERATED:name -->' in a Markdown file.

    Keeps README result tables in step with results files (no hand-typed numbers). Blocks whose markers are missing
    are skipped. Returns True if the file changed.
    """
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    new = text
    for name, lines in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN GENERATED:{re.escape(name)} -->).*?(<!-- END GENERATED:{re.escape(name)} -->)", re.S)
        body = "\n".join(lines).strip("\n")
        new = pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", new)
    if new != text:
        path.write_text(new, encoding="utf-8")
    return new != text


def write_scoreboard(audit: Dict[str, Any], replication: Optional[Dict[str, Any]], tables_dir: Path) -> Tuple[List[str], List[str]]:
    """Write tab_scoreboard.tex; return (written paths, markdown lines)."""
    rows = scoreboard_rows(audit, replication)

    def tex(s: str) -> str:
        # Braces are escaped first so that '{5,10,20}' prints as a set; the LaTeX we insert afterwards keeps its own braces.
        s = s.replace("{", "\\{").replace("}", "\\}")
        s = (s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("≤", "$\\le$").replace("≥", "$\\ge$").replace("×", "$\\times$")
             .replace("ρ", "$\\rho$").replace("∈", "$\\in$").replace("–", "--").replace("<", "$<$").replace(">", "$>$").replace("≈", "$\\approx$"))
        return _sci_tex(s)

    body = "\n".join(" & ".join(tex(c) for c in r) + " \\\\" for r in rows)
    p = tables_dir / "tab_scoreboard.tex"
    p.write_text("\\begin{tabular}{@{}p{2.1cm}p{3.4cm}p{4.6cm}p{2.9cm}p{2.0cm}@{}}\n\\toprule\n"
                 "Hypothesis & Preregistered rule & Literal verdict (audit) & As published 2026-12-05 & Evidence \\\\\n\\midrule\n"
                 + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    md = ["## Verdict Scoreboard: Literal Preregistration vs. As Published (audit 2026-12-06)\n",
          "| Hypothesis | Preregistered rule | Literal verdict (audit) | As published 2026-12-05 | Evidence |", "| :--- | :--- | :--- | :--- | :--- |"]
    md += [f"| {' | '.join(r)} |" for r in rows]
    md.append("")
    return [str(p)], md


def write_replication_table(rep: Dict[str, Any], tables_dir: Path) -> Tuple[List[str], List[str]]:
    rows_tex, md = [], ["## Confirmatory H6 Replication on Fresh Trajectories (addendum §2)\n",
                        "| Unit | Target | S (18 trajs) | p_perm neurons (exc/N) | p_perm dirs | Holm p Wilcoxon (neur) | Glass Δ | C1 | C2 | C3 | C4 loc | C5 | Literal |",
                        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |"]
    ok = {True: "✓", False: "✗"}
    for u in rep["confirmatory"]["units"]:
        md.append(f"| {u['unit']} | `{u['target_observable']}` | {u['S_target']:+.4g} | {_p(u['neurons']['p'])} ({u['neurons']['exceedances']}/{u['neurons']['n']}) | "
                  f"{_p(u['directions']['p'])} | {_p(u['p_adj_neur_wil'])} | {u['neurons']['glass_delta']:.1f} | {ok[u['c1']['pass']]} | {ok[u['c2']['pass']]} | "
                  f"{ok[u['c3']['pass']]} | {u['c4']['locality_mean']:.3f} | {ok[u['c5']['pass']]} | {'PASS' if u['replicates_literal'] else 'fail'} |")
        ck = {True: "\\cmark", False: "\\xmark"}
        rows_tex.append(f"{u['unit']} & \\texttt{{{u['target_observable'].replace('_', chr(92) + '_')}}} & ${u['S_target']:+.4f}$ & {_pt(u['neurons']['p'])} & "
                        f"{_pt(u['directions']['p'])} & {_pt(u['p_adj_neur_wil'])} & {u['neurons']['glass_delta']:.1f} & {ck[u['c1']['pass']]} & {ck[u['c2']['pass']]} & "
                        f"{ck[u['c3']['pass']]} & {u['c4']['locality_mean']:.2f} & {ck[u['c5']['pass']]} & {'\\textbf{pass}' if u['replicates_literal'] else 'fail'} \\\\")
    fam = rep['confirmatory']['family']
    md.append(f"\nFamily verdict: **{verdict_label(rep)}** ({fam['n_replicating_literal']}/{len(rep['confirmatory']['units'])} units replicate under the literal rules, {fam['n_replicating_strict']} under the strict rules).\n")
    p = tables_dir / "tab_replication.tex"
    p.write_text("\\begin{tabular}{@{}llrrrrrcccrcc@{}}\n\\toprule\nUnit & Target & $S$ & $p_{\\text{neur}}$ & $p_{\\text{dir}}$ & $p^{\\text{Holm}}_{\\text{Wil}}$ & "
                 "$\\Delta_{\\text{Glass}}$ & C1 & C2 & C3 & C4 & C5 & Literal \\\\\n\\midrule\n" + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    return [str(p)], md


# ------------------------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------------------------
def render_h1_aggregation_figure(audit: Dict[str, Any], out_path: Path) -> None:
    """Per-trajectory Top-K NMSE ratios by dataset (every trajectory shown), with each aggregation marked."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    r20 = _k_row(audit, 0.20)
    rng = np.random.default_rng(0)
    for i, (cond, lbl) in enumerate((("native", "Native Top-20%"), ("pca", "PCA Top-20%"), ("orth_q", "Random Orth-Q Top-20%"))):
        for ds in DS_LABEL:
            vals = [v for k, v in r20[cond]["per_trajectory"].items() if k.split(":")[0] == ds]
            x = i + {"rayleigh_benard": -0.27, "shear_flow": -0.09, "euler_multi_quadrants_openBC": 0.09, "turbulent_radiative_layer_2D": 0.27}[ds]
            ax1.scatter(x + rng.uniform(-0.04, 0.04, len(vals)), vals, s=26, color=DS_COLOR[ds], alpha=0.85,
                        label=f"{DS_LABEL[ds]} trajectory" if i == 0 else None, edgecolor="white", lw=0.4)
        med, pooled = r20[cond]["median"], r20[cond]["pooled_ratio_of_means"]
        ax1.errorbar(i + 0.42, med["estimate"], yerr=[[med["estimate"] - med["ci_low"]], [med["ci_high"] - med["estimate"]]], fmt="D", color="#0f172a",
                     capsize=4, ms=6, label="Median, 95% stratified bootstrap CI" if i == 0 else None)
        ax1.scatter(i + 0.42, pooled, marker="x", s=70, color="#dc2626", zorder=6, label="Pooled ratio-of-means (as published)" if i == 0 else None)
    ax1.axhline(2.0, ls="--", color="#dc2626", lw=1.3, label="Preregistered H1 bound (2.0×)")
    ax1.axhline(1.0, ls=":", color="#0f172a", lw=1.0)
    ax1.set_yscale("log")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Native Top-20%", "PCA Top-20%", "Random Orth-Q Top-20%"])
    ax1.set_ylabel("Per-trajectory 1-step NMSE / intact (log)")
    ax1.set_title("H1 at K = 20%: every held-out trajectory (n = 18)", fontweight="bold")
    ax1.legend(fontsize=7.4, loc="upper left", ncol=2)
    ax1.grid(True, axis="y", alpha=0.25)

    ks = [r["k_fraction"] * 100 for r in audit["sparsity"]["step1"]]
    for cond, col, mk, lbl in (("native", "#0284c7", "o", "Native"), ("pca", "#7c3aed", "^", "PCA"), ("orth_q", "#e11d48", "s", "Orth-Q"),
                               ("random_k", "#64748b", "x", "Random-K")):
        med = [r[cond]["median"]["estimate"] for r in audit["sparsity"]["step1"]]
        lo = [r[cond]["median"]["ci_low"] for r in audit["sparsity"]["step1"]]
        hi = [r[cond]["median"]["ci_high"] for r in audit["sparsity"]["step1"]]
        ax2.plot(ks, med, marker=mk, color=col, lw=2.0, label=f"{lbl}: median over 18 trajs")
        ax2.fill_between(ks, lo, hi, color=col, alpha=0.15)
    ax2.plot(ks, [r["native"]["pooled_ratio_of_means"] for r in audit["sparsity"]["step1"]], "o:", color="#0284c7", alpha=0.6, label="Native: pooled ratio-of-means")
    ax2.axhline(2.0, ls="--", color="#dc2626", lw=1.2)
    ax2.axhline(1.0, ls=":", color="#0f172a", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"{k:g}" for k in ks])
    ax2.set_xlabel("Retained units per layer K (%)")
    ax2.set_ylabel("1-step NMSE / intact (log)")
    ax2.set_title("Median per-trajectory ratio vs K (bands = 95% CI)", fontweight="bold")
    ax2.legend(fontsize=7.4)
    ax2.grid(True, alpha=0.25)
    fig.suptitle("[Audit / post hoc] The H1 verdict depends on aggregation: OOD TRL dominates the pooled mean", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def render_replication_figure(rep: Dict[str, Any], rep_dir: Path, out_path: Path) -> None:
    """Per unit: |S| of the target vs the full random-neuron and random-direction control distributions."""
    units = rep["confirmatory"]["units"]
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.2))
    for ax, u in zip(axes.flat, units):
        udir = rep_dir / f"L{u['layer']}_N{u['neuron']}"
        banks = {}
        for arm in ("neurons", "directions"):
            f = udir / f"{arm}.npz"
            if f.exists():
                with np.load(f) as z:
                    banks[arm] = np.abs(z["shifts"].mean(axis=1))
        # Log-spaced bins on a log x-axis keep the control distribution and a distant target both visible.
        pool = np.concatenate([c[c > 0] for c in banks.values()] + [np.array([abs(u["S_target"])])])
        bins = np.logspace(np.log10(pool.min()), np.log10(pool.max()), 60) if pool.min() > 0 and pool.max() > pool.min() else 60
        for arm, col in (("neurons", "#0284c7"), ("directions", "#7c3aed")):
            if arm in banks:
                c = banks[arm]
                ax.hist(c, bins=bins, color=col, alpha=0.55, label=f"random {arm} (N={len(c):,}{', futility stop' if u[arm]['stopped_early'] else ''})")
        ax.axvline(abs(u["S_target"]), color="#dc2626", lw=2.2, label=f"target |S| = {abs(u['S_target']):.3g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("count", fontsize=8)
        # Name the failed criteria (C4 with its locality value) so a "fail" panel is not read as a C2 failure.
        failed = [f"C4 = {u['c4']['locality_mean']:.2f} ≤ 0.60" if c == "c4" else c.upper()
                  for c in ("c1", "c2", "c3", "c4", "c5") if not u[c]["pass"]]
        verdict = ("PASS (literal; C4 trivial in final layer)" if u["c4"]["architecturally_trivial"] else "PASS (literal)") \
            if u["replicates_literal"] else f"fail: {', '.join(failed)}"
        ax.set_title(f"{u['unit']} → {u['target_observable']}\n{verdict}", fontsize=9.5, fontweight="bold",
                     color="#15803d" if u["replicates_literal"] else "#b91c1c")
        ax.set_xlabel("|mean shift over fresh trajectories| (log); C2 statistic only", fontsize=8)
        ax.legend(fontsize=6.6)
        ax.grid(True, alpha=0.2)
    for ax in list(axes.flat)[len(units):]:
        ax.axis("off")
    if len(units) < axes.size:  # Spare panel: the pre-specified decision rule (addendum section 2.3).
        list(axes.flat)[len(units)].text(
            0.02, 0.95, "How to read this figure\n\n"
            "• Red line: the target neuron's |mean shift| of its\n  observable at +2σ, over the fresh trajectories.\n"
            "• Histograms: the same statistic for every other neuron\n  of the layer (blue) and for random directions (purple).\n"
            "• C2 asks whether the red line sits in the far tail.\n\n"
            "Literal pass = C1 ∧ C2 ∧ C3 ∧ C4 ∧ C5\n(dose-response, controls, specificity + rollout,\n locality > 0.60, necessity / patching).\n\n"
            "Layer-31 locality is architecturally trivial: the\nfinal block writes straight to the detokenizer,\nwith no later attention to spread the edit.",
            transform=list(axes.flat)[len(units)].transAxes, va="top", ha="left", fontsize=8.6, family="monospace")
    fam = rep["confirmatory"]["family"]
    fig.suptitle(f"CONFIRMATORY H6 replication on {rep['provenance']['n_trajectories']} fresh trajectories: {verdict_label(rep)} "
                 f"({fam['n_replicating_literal']}/{len(units)} literal; verdict uses C1-C5, histograms show C2 only)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=170)
    plt.close(fig)


def render_controls_figure(ctrl: Dict[str, Any], out_path: Path) -> None:
    """Impulse retention vs norm-matched random-neuron impulses (per dataset) and pair additivity vs random pairs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    imp_labels = {"rayleigh_benard": "RB (walls: true mean u_y ≡ 0)", "shear_flow": "SF (periodic)"}
    for i, ds in enumerate(("rayleigh_benard", "shear_flow")):
        rec = ctrl["impulse"]["by_dataset"].get(ds)
        if not rec:
            continue
        cr = np.asarray(rec["control_retention"])
        ax1.scatter(np.full(len(cr), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(cr)), cr, s=22, color="#94a3b8",
                    label="norm-matched random neuron" if i == 0 else None)
        t = rec["target_retention"]
        ax1.errorbar(i + 0.25, t["estimate"], yerr=[[t["estimate"] - t["ci95_lo"]], [t["ci95_hi"] - t["estimate"]]], fmt="D", color="#dc2626", capsize=4,
                     label="target unit (95% trajectory-bootstrap CI)" if i == 0 else None)
        # The controls are matched in residual norm, not in effect: say how much larger the target's step-1 shift is,
        # and flag a trajectory-bootstrap CI that rests on too few clusters to mean anything.
        ratio = rec["target_step1_shift_mean_abs"] / max(rec["control_step1_shift_mean_abs_median"], 1e-30)
        imp_labels[ds] += f"\ntarget step-1 shift = {ratio:.0f}× median control's"
        if t.get("n_clusters", 99) < 3:
            imp_labels[ds] += f"\nonly {t['n_clusters']} trajectories: CI not meaningful"
    ax1.axhline(0.0, ls=":", color="#0f172a")
    ax1.axhline(1.0, ls=":", color="#0f172a", alpha=0.5)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([imp_labels["rayleigh_benard"], imp_labels["shear_flow"]], fontsize=8.5)
    ax1.set_ylabel("Sign-aligned retention (step-10 shift / step-1 shift)")
    u = ctrl["impulse"]
    ax1.set_title(f"[Post hoc] Impulse persistence, L{u['layer']} N{u['neuron']} ({u['observable']})", fontweight="bold")
    ax1.legend(fontsize=7.6)
    ax1.grid(True, axis="y", alpha=0.25)
    pair_labels = []
    for i, p in enumerate(ctrl["pair_additivity"]):
        null = np.asarray([n["ratio"] for n in p["null"]])
        ax2.scatter(np.full(len(null), i) + np.random.default_rng(10 + i).uniform(-0.12, 0.12, len(null)), null, s=22, color="#94a3b8",
                    label="random same-layer pair" if i == 0 else None)
        ax2.errorbar(i + 0.25, p["ratio"], yerr=[[p["ratio"] - p["ratio_ci95"][0]], [p["ratio_ci95"][1] - p["ratio"]]], fmt="D", color="#dc2626", capsize=4,
                     label="original pair (95% window-bootstrap CI)" if i == 0 else None)
        size = lambda r: abs(r["shift_a"]) + abs(r["shift_b"])  # noqa: E731
        eff = size(p) / max(float(np.median([size(n) for n in p["null"]])), 1e-30)
        pair_labels.append(f"L{p['layer']} N{p['neuron_a']}+N{p['neuron_b']} ({p['observable']})"
                           f"\ntarget |Δa|+|Δb| = {eff:.0f}× median random pair's")
    ax2.axhline(1.0, ls="--", color="#0f172a", lw=1.0, label="perfect additivity")
    ax2.set_xticks(range(len(ctrl["pair_additivity"])))
    ax2.set_xticklabels(pair_labels, fontsize=8.5)
    ax2.set_ylabel("Additivity ratio  mean(Δ_ab) / (mean Δ_a + mean Δ_b)")
    ax2.set_title("[Post hoc] Pair additivity vs random pairs", fontweight="bold")
    ax2.legend(fontsize=7.6)
    ax2.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
