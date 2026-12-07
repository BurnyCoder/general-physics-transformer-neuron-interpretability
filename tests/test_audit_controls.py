"""Tests for the post-hoc Run-4 audit controls (gphyt_interp/audit_controls.py)."""

from __future__ import annotations

import numpy as np
import torch

import gphyt_interp.audit_controls as ac
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.model_loader import build_tiny_test_model


def test_aligned_retention_is_sign_aligned_ratio_of_means() -> None:
    """Shifts that halve by the last step give 0.5 regardless of sign; a sign flip gives a negative retention."""
    d = np.array([[2.0, 1.5, 1.0], [-4.0, -3.0, -2.0]])
    assert abs(ac.aligned_retention(d) - 0.5) < 1e-12
    assert ac.aligned_retention(np.array([[1.0, -1.0]])) < 0


def test_additivity_stats_exact_for_linear_shifts() -> None:
    s = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]])
    st = ac.additivity_stats(s)
    assert abs(st["ratio"] - 1.0) < 1e-12 and st["interaction"] < 1e-12


def _wins(n: int, steps_out: int) -> list[TrajectoryWindow]:
    g = torch.Generator().manual_seed(3)
    return [
        TrajectoryWindow(x=torch.randn(4, 32, 16, 5, generator=g), y=torch.randn(steps_out, 32, 16, 5, generator=g),
                         dataset_name="rayleigh_benard" if i < n // 2 else "shear_flow", trajectory_id=i // 2, time_idx=50 + i,
                         dt_stride=1, active_channels=(0, 1, 3, 4))
        for i in range(n)
    ]


def test_impulse_and_pair_controls_run_on_tiny_model() -> None:
    """End-to-end CPU smoke run: shapes, per-dataset records, the RB constraint block, and the pair null."""
    torch.manual_seed(0)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16)).eval()
    dev, dt = torch.device("cpu"), torch.float32
    imp = ac.impulse_control(model, _wins(4, 3), layer=1, neuron=5, sigma=0.5, obs_name="vel_y", device=dev, dtype=dt, m_controls=3, n_steps=3)
    assert set(imp["by_dataset"]) == {"rayleigh_benard", "shear_flow"} and len(imp["control_ids"]) == 3 and 5 not in imp["control_ids"]
    assert "rb_mean_uy_offset_over_true_rms" in imp["by_dataset"]["rayleigh_benard"]
    assert np.asarray(imp["raw"]["control_shift_obs"]).shape == (3, 4, 3)
    pairs = [{"layer": 0, "neuron_a": 1, "neuron_b": 2, "observable": "vel_x", "sign_b": -1.0, "sigma_a": 0.3, "sigma_b": 0.4}]
    res = ac.pair_additivity_null(model, _wins(4, 1), pairs, {0: np.full(64, 0.3)}, dev, dt, m_null=4, n_boot=50)
    assert len(res) == 1 and len(res[0]["null"]) == 4 and np.asarray(res[0]["per_window_shifts"]).shape == (4, 3)
    assert res[0]["ratio_ci95"][0] <= res[0]["ratio_ci95"][1]
