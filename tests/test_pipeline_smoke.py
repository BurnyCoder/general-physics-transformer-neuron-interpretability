"""End-to-end integration smoke test across Pillars 1, 2, 3, and artifact check on a tiny PhysicsTransformer."""

from __future__ import annotations

import json
import torch

from gphyt_interp.census import compute_direct_field_lens, run_neuron_census
from gphyt_interp.data_loader import SyntheticPhysicsGenerator, TrajectoryWindow
from gphyt_interp.eval_descriptions import evaluate_rules_detection_and_recovery
from gphyt_interp.model_loader import build_tiny_test_model
from gphyt_interp.sparsity import run_cayley_rotational_recovery, run_sparsity_and_privileged_basis_suite
from gphyt_interp.steering import screen_steering_candidates_gradient, validate_steered_neuron
from gphyt_interp.subcircuits import analyze_subcircuits_and_modes


def _make_synthetic_windows(n_traj: int = 4) -> list[TrajectoryWindow]:
    gen = SyntheticPhysicsGenerator(height=32, width=16, n_steps=6)
    wins = []
    for tid in range(n_traj):
        seq = gen.lamb_oseen_vortex(circulation=1.0 + 0.3 * tid) if tid % 2 == 0 else gen.planar_shock(jump=1.5 + 0.2 * tid)
        wins.append(
            TrajectoryWindow(
                x=seq[:4],
                y=seq[4:6],
                dataset_name="vortex" if tid % 2 == 0 else "shock",
                trajectory_id=tid,
                time_idx=0,
                dt_stride=1,
                active_channels=(0, 1, 3, 4),
            )
        )
    return wins


def test_full_three_pillar_pipeline_smoke() -> None:
    """Verify Pillars 1, 2, and 3 execute end-to-end with valid JSON-serializable schemas."""
    torch.manual_seed(42)
    model = build_tiny_test_model(hidden_dim=16, mlp_dim=32, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    dev = torch.device("cpu")
    dt = torch.float32
    disc = _make_synthetic_windows(4)
    test = _make_synthetic_windows(4)

    # Pillar 1: Sparsity + Rotation recovery
    sp = run_sparsity_and_privileged_basis_suite(
        model, disc, test, layers=[0, 1], device=dev, dtype=dt,
        k_fractions=(0.25, 0.50), orth_seeds=(1,), rollout_steps=2, include_pca=True,
    )
    assert len(sp["topk_sweep"]) == 2
    assert json.dumps(sp, default=float)

    rot = run_cayley_rotational_recovery(torch.randn(64, 32), subspace_dim=16, steps=15, seeds=(0,), device=dev)
    assert rot["subspace_dim"] == 16
    assert rot["seed_runs"][0]["orthogonality_max_err"] < 1e-4

    # Pillar 2: Census + Direct Field Lens + Subcircuits + Detection/Recovery
    stamps = compute_direct_field_lens(model, layer=1)
    assert stamps.shape == (32, 16, 16, 5)

    census = run_neuron_census(model, disc, layers=[0, 1], device=dev, dtype=dt)
    census.pop("arrays")
    assert len(census["layer_summaries"]) == 2
    assert json.dumps(census, default=float)

    sub = analyze_subcircuits_and_modes(model, disc, target_layer=1, neuron_indices=[0, 1, 2, 3], device=dev, dtype=dt, n_firings_per_unit=8)
    assert sub["n_units"] == 4
    assert all(u["max_taylor_rec_err"] < 1e-3 for u in sub["native_units"])

    rec = evaluate_rules_detection_and_recovery(model, disc, test, layer=1, neuron_indices=[0, 1, 2, 3], device=dev, dtype=dt)
    assert len(rec["native_units"]) == 4

    # Pillar 3: Gradient screening + Causal Steering Validation
    scr = screen_steering_candidates_gradient(
        model, disc[:2], layers=[0, 1], device=dev, dtype=dt,
        target_observables=("kinetic_energy", "vorticity"), top_k_per_observable=2,
    )
    cand = scr["candidates_by_observable"]["kinetic_energy"][0]
    val = validate_steered_neuron(
        model, test[:3], layer=cand["layer"], neuron_idx=cand["neuron"],
        neuron_std=max(cand["neuron_std"], 0.1), neuron_mean=cand["neuron_mean"],
        target_observable="kinetic_energy", device=dev, dtype=dt,
        alphas=(-2.0, 0.0, 2.0), operating_alpha=2.0, n_random_controls=4, rollout_steps=2,
    )
    assert "criteria" in val and "passes_all_h6" in val["criteria"]
    assert json.dumps(val, default=float)
