"""Unit tests for linearized-LayerNorm exact Taylor attribution and Leiden mode clustering."""

from __future__ import annotations

import numpy as np
import torch

from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.model_loader import build_tiny_test_model
from gphyt_interp.subcircuits import (
    cluster_firing_profiles_leiden,
    compute_downstream_reader_effects,
    decompose_preactivation_exact,
)


def test_linearized_layernorm_taylor_decomposition_is_exact() -> None:
    """Sum of upstream contributions + effective bias MUST equal exact Layer 1 pre-activation z (<1e-4)."""
    torch.manual_seed(7)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    x = torch.randn(1, 4, 32, 16, 5)

    with torch.inference_mode():
        with temporary_hooks(model) as hm:
            writes = hm.record_residual_writes(max_layer=1)
            _ = model(x)

    _, up_lin, _, down_lin = get_mlp_modules(model, layer=1)
    for neuron_idx in (0, 13, 63):
        w_vec = up_lin.weight[neuron_idx].detach().float()
        b_val = float(up_lin.bias[neuron_idx].detach().item())
        dec = decompose_preactivation_exact(
            model=model,
            writes=writes,
            layer=1,
            token_coords=(0, 2, 1, 0),
            w_up_vec=w_vec,
            b_up_scalar=b_val,
        )
        assert dec["reconstruction_abs_err"] < 1e-4, f"Taylor error too large: {dec['reconstruction_abs_err']}"
        # Also verify against direct recorded pre-GELU activation!
        z_recorded = float(writes["pre_gelu"][1][0, 2, 1, 0, neuron_idx].item())
        assert abs(dec["z_reconstructed"] - z_recorded) < 1e-4

    # Downstream reader effects from layer 0 to layer 1 must have length d_mlp=64 and be finite.
    w_res0 = model.attention_blocks[0].mlp.mlp[2].weight[:, 5].detach().float()
    readers = compute_downstream_reader_effects(model, writes, layer=0, token_coords=(0, 1, 0, 0), write_vec_residual=w_res0, max_layer=1)
    assert readers.shape == (64,)
    assert np.all(np.isfinite(readers))
    assert float(readers.max()) > 0.0


def test_leiden_mode_clustering_recovers_two_distinct_subcircuits() -> None:
    """Synthetic firing profiles drawn from 2 orthogonal driver clusters must recover exactly 2 modes."""
    rng = np.random.default_rng(42)
    n_per = 15
    d_in = 40
    drv = np.zeros((2 * n_per, d_in), dtype=np.float32)
    sup = np.zeros((2 * n_per, d_in), dtype=np.float32)
    # Mode A driven by inputs 0..9; Mode B driven by inputs 20..29.
    drv[:n_per, :10] = 1.0 + 0.1 * rng.random((n_per, 10))
    drv[n_per:, 20:30] = 1.0 + 0.1 * rng.random((n_per, 10))
    sup[:n_per, 10:15] = 0.5 + 0.1 * rng.random((n_per, 5))
    sup[n_per:, 30:35] = 0.5 + 0.1 * rng.random((n_per, 5))

    res = cluster_firing_profiles_leiden(drv, sup, k_neighbors=6, resolution=1.0, seed=42)
    assert res["n_modes"] == 2
    assert 0.45 <= res["dominant_mode_frac"] <= 0.55


def test_subcircuit_analysis_uses_post_gelu_random_jacobian_and_unpaired_mwu() -> None:
    """Verify random-direction post-GELU Jacobian decomposition, per-component centering, and unbiased subset MWU."""
    from gphyt_interp.data_loader import TrajectoryWindow
    from gphyt_interp.subcircuits import analyze_subcircuits_and_modes

    torch.manual_seed(11)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=3, img_size=(4, 32, 16))
    wins = [
        TrajectoryWindow(
            x=torch.randn(4, 32, 16, 5),
            y=torch.randn(1, 32, 16, 5),
            dataset_name="rayleigh_benard" if i % 2 == 0 else "shear_flow",
            trajectory_id=i,
            time_idx=0,
            dt_stride=1,
            active_channels=(0, 1, 3, 4),
        )
        for i in range(4)
    ]
    res = analyze_subcircuits_and_modes(
        model=model,
        windows=wins,
        target_layer=1,
        neuron_indices=[0, 1, 2, 3],
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_firings_per_unit=8,
        seed=42,
        unit_groups=["top", "top", "rand", "rand"],
    )
    # Exact fp32 reconstruction for BOTH native neurons AND post-GELU random directions!
    assert max(u["max_taylor_rec_err"] for u in res["native_units"]) < 1e-4
    assert max(u["max_taylor_rec_err"] for u in res["random_units"]) < 1e-4
    # Unbiased rand subset and Mann-Whitney U fields must be populated.
    assert "unbiased_rand_subset" in res["summary"]
    assert "cliffs_delta" in res["summary"]["stat_reader_gini_native_gt_random"]
