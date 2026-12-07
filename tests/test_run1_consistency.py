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
