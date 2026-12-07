"""Tests for the confirmatory H6 replication (reports/preregistration-addendum-2026-12-06.md §2).

Covers the pure decision logic on synthetic control banks (including the pre-stated fact that complete
enumeration of a 5,120-neuron layer cannot reach Holm p_adj < 0.001 in a family of 7) and a CPU smoke
run of the GPU measurement path (prefix cache, checkpoint/resume, futility stop) on a tiny GPhyT.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import gphyt_interp.h6_replication as h6
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.model_loader import build_tiny_test_model


def test_permutation_p_counts_two_sided_exceedances_phipson_smyth() -> None:
    """p = (1 + #{|c| >= |t|}) / (N + 1)."""
    r = h6.permutation_p(-5.0, np.arange(1, 10, dtype=float), two_sided=True)
    assert r["exceedances"] == 5 and abs(r["p"] - 6 / 10) < 1e-12
    r1 = h6.permutation_p(5.0, np.array([-9.0, 1.0, 6.0]), two_sided=False)
    assert r1["exceedances"] == 1 and abs(r1["p"] - 2 / 4) < 1e-12


def _synthetic_unit(rng: np.random.Generator, strength: float, n_neur: int = 5119, n_dir: int = 300, n_traj: int = 18) -> tuple[dict, dict]:
    core = {
        "op_shift_traj": list(strength + 0.01 * rng.standard_normal(n_traj)),
        "op_collat_traj": list(0.01 * np.ones(n_traj)),
        "target_rms": 1.0,
        "dose_alphas": list(h6.DOSE_ALPHAS),
        "dose_shift_means": [strength * a / 2 for a in h6.DOSE_ALPHAS],
        "rollout": {"all_finite": True, "max_abs_ratio": 1.1, "ke_ratio_min": 0.9, "ke_ratio_max": 1.1, "div_ratio_max": 1.2},
        "locality_mean": 0.7,
        "is_final_layer": False,
        "ablation_signed_shift": 0.5,
        "patch_shift": 0.3,
    }
    arms = {
        "neurons": {"shifts": 0.01 * rng.standard_normal((n_neur, n_traj)), "collat": 0.01 * np.ones((n_neur, n_traj))},
        "directions": {"shifts": 0.01 * rng.standard_normal((n_dir, n_traj)), "collat": 0.01 * np.ones((n_dir, n_traj))},
        "ablation": {"stat": 0.01 * rng.standard_normal(1000)},
        "patch": {"stat": 0.01 * rng.standard_normal(1000)},
    }
    return core, arms


def test_family_holm_literal_vs_strict_and_unattainable_neuron_permutation_arm() -> None:
    """Complete enumeration (5,119 controls, 0 exceedances) gives p = 1/5120 -> Holm-7 p_adj = 7/5120 > 0.001.

    The Wilcoxon arm (18 trajectories, all positive) still reaches p_adj < 0.001, so the literal C2 passes
    while C2-strict-perm does not: exactly the situation stated in advance in the addendum.
    """
    rng = np.random.default_rng(0)
    units = []
    for _ in range(7):
        core, arms = _synthetic_unit(rng, strength=1.0)
        units.append(h6.summarize_unit(core, arms))
    assert all(abs(u["neurons"]["p"] - 1 / 5120) < 1e-12 for u in units)
    fam = h6.apply_family_holm(units)
    u0 = fam[0]
    assert abs(u0["p_adj_neur_perm"] - 7 / 5120) < 1e-12 and u0["p_adj_neur_perm"] > 0.001
    assert u0["p_adj_neur_wil"] < 0.001 and u0["neurons"]["glass_delta"] > 1.5
    assert u0["c2"]["pass"] and not u0["c2"]["pass_strict_perm"]
    assert u0["c1"]["pass"] and u0["c3"]["pass"] and u0["c4"]["pass"] and u0["c5"]["pass"]
    assert u0["replicates_literal"] and not u0["replicates_strict"]
    assert h6.family_verdict(fam)["verdict"] == "confirmed"


def test_family_verdict_falsified_for_null_units_and_trivial_locality_flag() -> None:
    """Units whose target is indistinguishable from controls must not replicate; L31-only passes are flagged."""
    rng = np.random.default_rng(1)
    null_units = []
    for _ in range(7):
        core, arms = _synthetic_unit(rng, strength=0.0)
        core["dose_shift_means"] = list(0.01 * rng.standard_normal(7))
        null_units.append(h6.summarize_unit(core, arms))
    fam = h6.apply_family_holm(null_units)
    assert not any(u["replicates_literal"] for u in fam)
    assert h6.family_verdict(fam)["verdict"] == "falsified"

    strong = []
    for i in range(7):
        core, arms = _synthetic_unit(rng, strength=1.0)
        core["is_final_layer"] = True
        core["locality_mean"] = 1.0 if i == 0 else 0.1
        strong.append(h6.summarize_unit(core, arms))
    v = h6.family_verdict(h6.apply_family_holm(strong))
    assert v["verdict"] == "confirmed_trivial_locality_only" and v["n_replicating_literal"] == 1


def _tiny_windows(n: int = 6) -> list[TrajectoryWindow]:
    g = torch.Generator().manual_seed(7)
    return [
        TrajectoryWindow(
            x=torch.randn(4, 32, 16, 5, generator=g),
            y=torch.randn(1, 32, 16, 5, generator=g),
            dataset_name="rayleigh_benard" if i % 2 == 0 else "shear_flow",
            trajectory_id=i,
            time_idx=98,
            dt_stride=1,
            active_channels=(0, 1, 3, 4) if i % 2 == 0 else (0, 3, 4),
        )
        for i in range(n)
    ]


def test_gpu_path_smoke_on_tiny_model_with_resume_and_futility(tmp_path: Path, monkeypatch) -> None:
    """Measurement path runs end to end on CPU, checkpoints resume to identical arrays, futility stops early."""
    monkeypatch.setattr(h6, "N_DIRECTIONS", 12)
    monkeypatch.setattr(h6, "N_C5_CONTROLS", 5)
    monkeypatch.setattr(h6, "CHUNK", 4)
    monkeypatch.setattr(h6, "FUTILITY_MIN_DRAWS", 8)
    monkeypatch.setattr(h6, "FUTILITY_H", 1)
    torch.manual_seed(0)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16)).eval()
    wins = _tiny_windows(6)
    dev, dt = torch.device("cpu"), torch.float32
    ctx = h6.build_unit_context(model, wins, layer=0, neuron=3, target="vel_x", sigma=0.5, mean=0.0, device=dev, dtype=dt, batch=4)
    assert ctx.prefix_max_abs_diff < 1e-5
    core = h6.measure_unit_core(ctx, wins, dev, dt)
    assert len(core["dose_shift_means"]) == 7 and len(core["locality_per_window"]) == 6
    assert len(core["patch_pairs"]) == 2 and len(core["ablation_windows"]) == 3

    import logging

    log = logging.getLogger("test_h6")
    with torch.inference_mode():
        d1 = h6.run_c2_arm(ctx, "directions", tmp_path / "directions.npz", log)
        d2 = h6.run_c2_arm(ctx, "directions", tmp_path / "directions.npz", log)  # resume from complete checkpoint
    assert np.array_equal(d1["shifts"], d2["shifts"])
    # Resume from a PARTIAL checkpoint, then overwrite it: the loaded file must be closed or Windows os.replace
    # fails (WinError 5). The resumed bank must equal an uninterrupted one bit for bit.
    monkeypatch.setattr(h6, "FUTILITY_MIN_DRAWS", 10_000)
    with torch.inference_mode():
        full = h6.run_c2_arm(ctx, "directions", tmp_path / "full.npz", log)
        h6._save_npz(tmp_path / "part.npz", ids=np.arange(4), shifts=full["shifts"][:4], collat=full["collat"][:4],
                     complete=np.asarray(False), stopped_early=np.asarray(False))
        resumed = h6.run_c2_arm(ctx, "directions", tmp_path / "part.npz", log)
    assert np.allclose(resumed["shifts"], full["shifts"], atol=1e-6) and resumed["shifts"].shape[0] == 12
    # A weak random-noise target on a 2-layer toy model has many exceedances -> futility stop after >= 8 draws.
    assert d1["stopped_early"] or d1["shifts"].shape[0] == 12
    c5 = h6.run_c5_arms(ctx, core, np.zeros(64, dtype=np.float32), tmp_path / "c5.npz", log)
    assert c5["ablation"]["stat"].shape == (5,) and c5["patch"]["stat"].shape == (5,)
    assert len(h6.neuron_control_order(0, 3, 64)) == 63 and 3 not in h6.neuron_control_order(0, 3, 64)


def test_replication_artifacts_render_from_synthetic_payload(tmp_path: Path) -> None:
    """Table, macros and figure for the final replication JSON run end to end (synthetic data, no real results)."""
    from gphyt_interp import audit_artifacts as aa

    rng = np.random.default_rng(3)
    units, rep_dir = [], tmp_path / "run5"
    for i, (L, n, target) in enumerate(h6.REPLICATION_UNITS):
        core, arms = _synthetic_unit(rng, strength=1.0 if i % 2 == 0 else 0.0, n_dir=200)
        core["is_final_layer"] = L == 31
        st = h6.summarize_unit(core, arms)
        st.update({"unit": f"L{L} N{n}", "layer": L, "neuron": n, "target_observable": target, "n_windows": 18})
        units.append(st)
        (rep_dir / f"L{L}_N{n}").mkdir(parents=True)
        for arm in ("neurons", "directions"):
            np.savez_compressed(rep_dir / f"L{L}_N{n}" / f"{arm}.npz", shifts=arms[arm]["shifts"])
    units = h6.apply_family_holm(units)
    rep = {"provenance": {"n_windows": 18, "n_trajectories": 18}, "constants": {"n_directions": 200, "n_c5_controls": 1000},
           "confirmatory": {"units": units, "family": h6.family_verdict(units)},
           # Same shape as the amended validator's records: flags nested under "criteria" (steering.py writes them there).
           "exploratory_amended": [{"layer": 31, "neuron": 213, "criteria": {"passes_all_h6": True, "passes_h6_broadcast": True}},
                                   {"layer": 26, "neuron": 886, "criteria": {"passes_all_h6": False, "passes_h6_broadcast": True}},
                                   {"layer": 9, "neuron": 1899, "criteria": {"passes_all_h6": False, "passes_h6_broadcast": False}}],
           "wall_clock_hours": 1.0}
    paths, md = aa.write_replication_table(rep, tmp_path)
    tex = Path(paths[0]).read_text(encoding="utf-8")
    assert tex.count(r"\\" + "\n") >= 8 and "e-0" not in tex  # header + 7 rows; p-values LaTeX-formatted
    assert sum(line.startswith("| L") for line in md) == 7
    macros = "\n".join(aa.replication_macros(rep))
    assert r"\newcommand{\RepAmendedPass}{1}" in macros and r"\newcommand{\RepAmendedBcast}{1}" in macros
    assert r"\newcommand{\RepAmendedPassUnits}{L31 N213}" in macros and r"\newcommand{\RepAmendedBcastUnits}{L26 N886}" in macros
    assert not any(ch.isdigit() for line in macros.splitlines() for ch in line.split("}")[0])  # LaTeX names: letters only
    aa.render_replication_figure(rep, rep_dir, tmp_path / "fig8.png")
    assert (tmp_path / "fig8.png").stat().st_size > 10_000
