"""Tests for the old-vs-clean Run-1 consistency comparison (audit addendum section 3, item 1).

Global context:
    `--phase run1_clean --results-subdir run1_clean_rerun` re-runs Run 1 from committed code into a separate folder.
    `run1_consistency.compare_sparsity` lines the two files up per K and condition so that a provenance break
    (the original files contain a key no committed code writes) shows up as a numeric difference.
"""

from gphyt_interp.run1_consistency import compare_rotation, compare_sparsity


def _sweep(native, pca, traj_ids=("a#0", "b#0")):
    """Minimal stand-in for one horizon of run1_sparsity_<variant>.json."""
    return {"intact": {"trajectory_ids": list(traj_ids), "nmse_ci": {"mean": 1.0}},
            "topk_sweep": [{"k_fraction": 0.2, "native_ratio": native, "orth_q_ratio": 2.0, "random_k_ratio": 10.0,
                            "complement_ratio": 23.0, "pca_ratio": pca}]}


def test_compare_sparsity_reports_relative_differences_per_condition():
    old = {"step1": _sweep(1.00, 0.96)}
    new = {"step1": _sweep(1.01, 0.80), "loss_convention": None}
    out = compare_sparsity(old, new)
    row = out["step1"]["rows"][0]
    assert abs(row["native_ratio"]["rel_diff"] - 0.01) < 1e-12
    assert row["orth_q_ratio"]["rel_diff"] == 0.0
    assert out["step1"]["same_trajectories"] is True
    # PCA is expected to change (basis now fitted on >= 8,192 tokens), so it is kept out of the summary max.
    assert abs(out["step1"]["max_abs_rel_diff_excluding_pca"] - 0.01) < 1e-12
    assert abs(out["step1"]["pca_rel_diff"][0] - (0.80 / 0.96 - 1)) < 1e-12


def test_compare_sparsity_flags_different_trajectory_sets():
    out = compare_sparsity({"step1": _sweep(1.0, 1.0)}, {"step1": _sweep(1.0, 1.0, traj_ids=("a#0", "c#0"))})
    assert out["step1"]["same_trajectories"] is False


def test_compare_rotation_per_layer():
    old = {"layers": {"L6": {"mean_hungarian_cos": 0.28, "null_mean_cos": 0.24, "p_value_vs_null": 0.001}}}
    new = {"layers": {"L6": {"mean_hungarian_cos": 0.27, "null_mean_cos": 0.24, "p_value_vs_null": 0.001}}}
    out = compare_rotation(old, new)
    assert abs(out["L6"]["mean_hungarian_cos"]["new"] - 0.27) < 1e-12
    assert abs(out["L6"]["mean_hungarian_cos"]["rel_diff"] - (0.27 / 0.28 - 1)) < 1e-12


def test_consistency_macros_have_letter_only_names_and_signed_percentages():
    from gphyt_interp.audit_artifacts import consistency_macros

    cons = {"sparsity": compare_sparsity({"step1": _sweep(1.00, 0.96)}, {"step1": _sweep(1.01, 0.80)})}
    macros = consistency_macros(cons)
    names = [m.split("}")[0] for m in macros]
    assert all(not any(ch.isdigit() for ch in n) for n in names)
    assert any(m.endswith("{+0.00}") and "CleanOneIntactRel" in m for m in macros)
    assert any(m.endswith("{1.00}") and "CleanOneMaxRelExPCA" in m for m in macros)


def test_h1_per_channel_aggregates_per_trajectory_and_drops_quiescent_windows():
    from gphyt_interp.audit_artifacts import consistency_macros
    from gphyt_interp.run1_consistency import h1_per_channel

    # Two in-distribution trajectories (RB, SF) and one TRL trajectory; RB has a quiescent t0 = 0 window whose
    # per-channel NMSE is huge for both intact and ablated runs (near-zero velocity power).
    ids = ["rayleigh_benard:1", "shear_flow:0", "turbulent_radiative_layer_2D:0"]
    win_ids = ["rayleigh_benard:1", "rayleigh_benard:1", "shear_flow:0", "turbulent_radiative_layer_2D:0"]
    win_t0 = [0, 62, 62, 62]
    intact_w, native_w = [1000.0, 1.0, 1.0, 1.0], [1100.0, 4.0, 3.0, 0.5]
    mean = lambda w: [sum(v for v, t in zip(w, win_ids) if t == i) / win_ids.count(i) for i in ids]  # noqa: E731
    new = {"step1": {"intact": {"trajectory_ids": ids, "window_traj_ids": win_ids, "window_t0": win_t0,
                                "win_nmse_per_channel": intact_w, "traj_nmse_per_channel": mean(intact_w)},
                     "topk_sweep": [{"k_fraction": 0.2, "raw": {"native": {"win_nmse_per_channel": native_w,
                                                                           "traj_nmse_per_channel": mean(native_w)}}}]}}
    out = h1_per_channel(new, n_boot=200)
    dev = out["native/developed_t0_gt_0"]["populations"]["in_distribution"]
    assert dev["n"] == 2 and dev["n_ratio_gt_2"] == 2 and abs(dev["min_ratio"] - 3.0) < 1e-12  # RB 4/1, SF 3/1
    allw = out["native/all_windows"]["populations"]["in_distribution"]
    assert abs(allw["min_ratio"] - (1104.0 / 1001.0)) < 1e-12  # the quiescent window dominates the RB mean
    assert out["native/developed_t0_gt_0"]["populations"]["trl"]["median"] == 0.5
    macros = consistency_macros({"h1_per_channel": out})
    assert any("CleanHOneDevIDNGtTwo}{2}" in m for m in macros) and any("CleanHOneNDevTraj}{3}" in m for m in macros)
    assert all(not any(ch.isdigit() for ch in m.split("}")[0]) for m in macros)


def test_max_shared_numeric_rel_diff_compares_only_shared_numeric_leaves():
    from gphyt_interp.run1_consistency import max_shared_numeric_rel_diff

    old = {"a": 1.0, "b": [2.0, 4.0], "flag": True, "gone": 5.0, "nested": {"x": 10.0}}
    new = {"a": 1.0, "b": [2.0, 5.0], "flag": False, "added": 7.0, "nested": {"x": 10.0}}
    out = max_shared_numeric_rel_diff(old, new)
    assert abs(out["max_rel_diff"] - 0.25) < 1e-12 and out["path"] == "/b[1]"
    assert out["n_compared"] == 4 and out["n_only_old"] == 1 and out["n_only_new"] == 1  # booleans skipped
    assert max_shared_numeric_rel_diff(old, old)["max_rel_diff"] == 0.0
