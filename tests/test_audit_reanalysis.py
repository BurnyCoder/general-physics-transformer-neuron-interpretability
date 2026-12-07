"""Tests for the offline audit re-analysis (literal preregistration rules on stored results)."""

from __future__ import annotations

import numpy as np

from gphyt_interp.audit_reanalysis import h2b_reanalysis, h3c_reanalysis, h6_literal_vs_amended, ratio_aggregates, stratified_bootstrap_ci


def test_pooled_ratio_is_dominated_by_large_denominator_dataset() -> None:
    """Ratio-of-means is pulled to the high-error dataset; medians/geomeans weight trajectories equally."""
    ids = ["rayleigh_benard:0", "rayleigh_benard:1", "turbulent_radiative_layer_2D:0", "turbulent_radiative_layer_2D:1"]
    den = [0.001, 0.001, 1.0, 1.0]
    num = [0.010, 0.010, 0.9, 0.9]  # RB 10x worse, TRL 0.9x
    r = ratio_aggregates(ids, num, den, n_boot=200)
    assert abs(r["pooled_ratio_of_means"] - (1.82 / 2.002)) < 1e-9 and r["pooled_ratio_of_means"] < 1.0
    assert abs(r["populations"]["in_distribution"]["median"] - 10.0) < 1e-9
    assert r["populations"]["in_distribution"]["n_ratio_gt_2"] == 2
    assert r["denominator_share"]["turbulent_radiative_layer_2D"] > 0.99


def test_stratified_bootstrap_keeps_every_stratum() -> None:
    """Each resample keeps the per-dataset trajectory counts, so a constant-per-stratum mean is stable."""
    v = np.array([1.0, 1.0, 5.0, 5.0, 5.0])
    ci = stratified_bootstrap_ci(v, ["a", "a", "b", "b", "b"], np.mean, n_boot=500)
    assert abs(ci["ci_low"] - 3.4) < 1e-9 and abs(ci["ci_high"] - 3.4) < 1e-9


def test_h2b_prereg_rule_and_holm() -> None:
    rot = {"layers": {f"L{i}": {"mean_hungarian_cos": 0.28, "null_mean_cos": 0.24, "null_std_cos": 0.0025, "n_null": 1000,
                                 "p_value_vs_null": 1 / 1001, "subspace_dim": 128, "d_total": 5120} for i in range(3)}}
    out = h2b_reanalysis(rot)
    assert out["prereg_rule_all_layers_pass"]
    assert all(abs(v["p_adj_holm_3_layers"] - 3 / 1001) < 1e-12 for v in out["layers"].values())


def test_h6_literal_c2_unattainable_with_100_controls_and_21_candidates() -> None:
    """With M=100 and a Holm family of 21, the smallest attainable p_adj is 21/101 > 0.001."""
    rng = np.random.default_rng(0)
    row = {
        "layer": 26, "neuron": 1, "target_observable": "vel_x", "operating_target_shift": 1.0,
        "vs_random_neurons": {"p_value": 1 / 101, "m": 100}, "vs_random_directions": {"p_value": 1 / 101, "m": 100},
        "counterfactual_patch_vs_random": {"p_value": 1 / 21}, "mean_ablation_vs_random": {"p_adj_holm": 0.8},
        "random_neuron_shifts": list(0.01 * rng.standard_normal(100)), "random_direction_shifts": list(0.01 * rng.standard_normal(100)),
        "monotonicity_spearman_rho": 1.0, "monotonicity_p_value": 0.0, "operating_specificity_ratio": 9.0, "control_specificity_p95": 1.0,
        "rollout_finite": True, "rollout_bounded": True, "localized_patch_energy_frac": 0.6002, "is_final_layer_trivial_locality": False,
        "counterfactual_patch_shift": -1.0, "mean_ablation_signed_shift": 0.1, "criteria": {"passes_all_h6": True},
    }
    out = h6_literal_vs_amended({"verified_neurons": [dict(row, neuron=i) for i in range(21)]})
    c = out["candidates"][0]
    assert abs(c["min_attainable_p_adj_c2"] - 21 / 101) < 1e-12 and not out["literal_c2_attainable_for_any"]
    assert not c["literal"]["c2"] and c["literal"]["c4"] and c["literal"]["c5"]
    assert out["n_literal_pass"] == 0 and out["n_amended_pass_all"] == 21


def test_h3c_random_direction_control_flags_non_native_trend() -> None:
    # Native and random selectivity both rise with scale: each gets rho = +1, so the trend is not native-specific.
    nat, rnd = [0.44, 0.45, 0.46, 0.47], [0.47, 0.475, 0.48, 0.49]
    runs = {v: {"num_params": n, "dtype": "bfloat16",
                "sparsity": {"topk_sweep": [{"k_fraction": k, "native_ratio": 4.0 - i} for k in (0.05, 0.10, 0.20)]},
                "census": {"overall_native_corr_ci": {"mean": 0.4}, "overall_native_spearman_ci": {"mean": nat[i]},
                           "overall_random_spearman_ci": {"mean": rnd[i]}}}
            for i, (v, n) in enumerate(zip(("S", "M", "L", "XL"), (8e6, 1.1e8, 3.8e8, 8e8)))}
    sx = h3c_reanalysis(runs)["spearman_exact"]
    assert sx["native_mean_abs_spearman"]["rho"] == 1.0 and sx["random_mean_abs_spearman"]["rho"] == 1.0
    assert abs(sx["neg_native_ratio_top10"]["p_exact"] - 1 / 24) < 1e-12


def test_pooled_ratio_ci_brackets_the_ratio_of_means_and_resamples_pairs() -> None:
    """Fig. 1 error bars: paired, dataset-stratified trajectory bootstrap of mean(sparse) / mean(intact)."""
    from gphyt_interp.audit_reanalysis import pooled_ratio_ci

    ids = ["rayleigh_benard:0", "rayleigh_benard:1", "turbulent_radiative_layer_2D:0", "turbulent_radiative_layer_2D:1"]
    num, den = [2.0, 4.0, 90.0, 110.0], [1.0, 1.0, 100.0, 100.0]
    ci = pooled_ratio_ci(ids, num, den, n_boot=500)
    assert abs(ci["estimate"] - 206.0 / 202.0) < 1e-12
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    # Identical per-trajectory ratios -> zero-width CI only if numerator and denominator are resampled together.
    flat = pooled_ratio_ci(ids, [2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0], n_boot=200)
    assert abs(flat["ci_low"] - 2.0) < 1e-12 and abs(flat["ci_high"] - 2.0) < 1e-12
