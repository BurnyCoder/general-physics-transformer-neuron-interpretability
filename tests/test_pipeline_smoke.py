"""End-to-end smoke tests for steering direction/locality guards and reproducible R4.2 fine-tuning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gphyt_interp.config import InterpConfig
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.model_loader import build_tiny_test_model
from gphyt_interp.steering import validate_steered_neuron


def _make_tiny_windows(n_wins: int = 4, n_out: int = 10) -> list[TrajectoryWindow]:
    torch.manual_seed(99)
    wins = []
    for i in range(n_wins):
        wins.append(
            TrajectoryWindow(
                x=torch.randn(4, 32, 16, 5),
                y=torch.randn(n_out, 32, 16, 5),
                dataset_name="rayleigh_benard" if i < 2 else "shear_flow",
                trajectory_id=i,
                time_idx=0,
                dt_stride=1,
                active_channels=(0, 1, 3, 4) if i < 2 else (0, 3, 4),
            )
        )
    return wins


def test_validate_steered_neuron_flags_final_layer_locality_and_enforces_signed_c5() -> None:
    """Steering validation must flag L_max trivial locality, compute RMS-scaled specificity, and enforce signed C5."""
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    wins = _make_tiny_windows(n_wins=4, n_out=4)
    layer_means = np.zeros(64, dtype=np.float32)

    # Final layer (layer=1 of 2) MUST be flagged as architecturally trivial 100% 1-step locality.
    res_last = validate_steered_neuron(
        model=model,
        test_windows=wins,
        layer=1,
        neuron_idx=0,
        neuron_std=0.5,
        neuron_mean=0.0,
        target_observable="vel_x",
        device=torch.device("cpu"),
        dtype=torch.float32,
        alphas=(-2.0, 0.0, 2.0),
        operating_alpha=2.0,
        n_random_controls=5,
        rollout_steps=3,
        batch_size=2,
        seed=42,
        layer_neuron_means=layer_means,
    )
    assert res_last["is_final_layer_trivial_locality"] is True
    assert res_last["localized_patch_energy_frac"] > 0.999
    assert "shapiro_p" in res_last["vs_random_neurons"]
    assert "localized_step3_energy_frac" in res_last
    assert "rollout_bounded" in res_last
    assert "c5_patch_ok" in res_last["criteria"] and "c5_ablate_ok" in res_last["criteria"]

    # Non-final layer (layer=0 of 2) MUST NOT be flagged as trivial final-layer locality.
    res_deep = validate_steered_neuron(
        model=model,
        test_windows=wins,
        layer=0,
        neuron_idx=0,
        neuron_std=0.5,
        neuron_mean=0.0,
        target_observable="vel_x",
        device=torch.device("cpu"),
        dtype=torch.float32,
        alphas=(-2.0, 0.0, 2.0),
        operating_alpha=2.0,
        n_random_controls=5,
        rollout_steps=3,
        batch_size=2,
        seed=42,
        layer_neuron_means=layer_means,
    )
    assert res_deep["is_final_layer_trivial_locality"] is False


def test_run4_recovery_finetune_smoke(tmp_path: Path, monkeypatch) -> None:
    """Reproducible R4.2 sparse recovery fine-tuning must run end-to-end and write valid JSON schema."""
    from gphyt_interp import experiments

    tiny = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    monkeypatch.setattr(experiments, "load_gphyt_model", lambda *a, device=None, **kw: tiny.to(device) if device is not None else tiny)

    cfg = InterpConfig(
        storage_root=tmp_path,
        data_dir=tmp_path / "data",
        ckpt_dir=tmp_path / "ckpt",
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        logs_dir=tmp_path / "logs",
        site_dir=tmp_path / "site",
    )
    cfg.ensure_dirs()
    wins = _make_tiny_windows(n_wins=4, n_out=4)
    splits = {"discovery": wins[:2], "val": wins[2:3], "test": wins[2:]}

    out = experiments.run4_recovery_finetune(
        cfg=cfg,
        variant="S",
        dtype_name="float32",
        splits=splits,
        rollout_test_windows=wins[2:],
        k_fraction=0.25,
        steps=4,
        lr=1e-4,
        seed=42,
    )
    assert (cfg.results_dir / "run4_recovery_finetune_S.json").exists()
    assert "post_ft_top10_step1_ratio" in out
    assert "post_ft_top10_rollout10_ratio" in out
    assert len(out["train_curve"]) >= 2


def test_sparsity_suite_stores_per_channel_raw_arrays_floor_and_abs_ranking() -> None:
    """Audit additions: raw per-channel arrays for every condition, |a| ranking, complement test, K=100% floor."""
    from gphyt_interp.sparsity import run_sparsity_and_privileged_basis_suite

    torch.manual_seed(5)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16)).eval()
    disc = _make_tiny_windows(n_wins=4, n_out=2)
    test = _make_tiny_windows(n_wins=4, n_out=2)
    res = run_sparsity_and_privileged_basis_suite(
        model, disc, test, layers=[0, 1], device=torch.device("cpu"), dtype=torch.float32,
        k_fractions=(0.25, 0.5), orth_seeds=(101,), rollout_steps=2, include_pca=True, pca_max_tokens=128,
    )
    e = res["topk_sweep"][0]
    for c in ("native", "native_abs", "complement", "random_k", "orth_q", "pca"):
        assert len(e["raw"][c]["traj_nmse_per_channel"]) == res["intact"]["n_trajectories"]
        assert len(e["raw"][c]["win_nmse_per_channel_final_step"]) == res["intact"]["n_windows"]
    assert "p_adj_holm" in e["stat_comp_minus_native"]
    assert res["n_pca_tokens"] == 32  # all 4 windows x 8 tokens of the tiny model (< pca_max_tokens)
    # fp32 rotation round trip at K = 100 % reproduces the intact model.
    assert abs(res["rotation_roundtrip_floor"]["identity_k100_ratio"] - 1.0) < 1e-4
    assert abs(res["rotation_roundtrip_floor"]["orth_q_seed101_k100_ratio"] - 1.0) < 1e-3
    assert res["intact"]["window_t0"] == [0, 0, 0, 0]


def test_frozen_shortlist_from_verified_rebuilds_candidates_and_high_power_set(tmp_path: Path) -> None:
    """The published Run-1A verification must be re-runnable from its own stored record (audit plan, Step 2)."""
    import json

    from gphyt_interp.experiments import frozen_shortlist_from_verified

    rows = [{"layer": 31, "neuron": 213, "neuron_mean": 0.1, "neuron_std": 0.5, "target_observable": "vel_y",
             "screening_composite": 2.0, "random_neuron_shifts": [0.0] * 100},
            {"layer": 8, "neuron": 1368, "neuron_mean": -0.2, "neuron_std": 0.3, "target_observable": "vorticity",
             "screening_composite": 1.0, "random_neuron_shifts": [0.0] * 30}]
    path = tmp_path / "run1_steering_verified_XL.json"
    path.write_text(json.dumps({"verified_neurons": rows}))
    shortlist, high_power, n_hp = frozen_shortlist_from_verified(path)
    assert [(c["layer"], c["neuron"], c["observable"]) for c in shortlist] == [(31, 213, "vel_y"), (8, 1368, "vorticity")]
    assert shortlist[0]["neuron_mean"] == 0.1 and shortlist[1]["neuron_std"] == 0.3
    assert shortlist[0]["screening_composite"] == 2.0
    assert high_power == [(31, 213)] and n_hp == 100
