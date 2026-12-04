"""Unit tests for BatchTopK SAE training/resuming and trajectory statistical utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gphyt_interp.sae_baseline import train_batchtopk_sae
from gphyt_interp.stats import (
    aggregate_by_trajectory,
    gini_coefficient,
    holm_bonferroni,
    paired_bootstrap_ci,
    permutation_test_against_controls,
)


def test_batchtopk_sae_enforces_l0_reduces_fvu_and_resumes_cleanly(tmp_path: Path) -> None:
    """BatchTopK SAE must enforce L0 <= k, decrease FVU on sparse synthetic data, and resume from checkpoint."""
    torch.manual_seed(0)
    # Generate sparse ground-truth dictionary data: 32-dim observed from 64-dim 4-sparse latents.
    true_dict = torch.randn(32, 64)
    true_dict = true_dict / true_dict.norm(dim=0, keepdim=True)
    n_tr, n_va = 512, 128
    z_tr = torch.zeros(n_tr, 64)
    z_va = torch.zeros(n_va, 64)
    for z in (z_tr, z_va):
        idx = torch.randint(0, 64, (z.shape[0], 4))
        vals = torch.rand(z.shape[0], 4) + 0.5
        z.scatter_(1, idx, vals)
    x_tr = z_tr @ true_dict.T
    x_va = z_va @ true_dict.T

    ckpt = tmp_path / "sae_test.pt"
    sae1, meta1 = train_batchtopk_sae(
        x_tr, x_va, expansion_factor=2, k=4, steps=100, batch_size=128, lr=5e-3,
        seed=0, device=torch.device("cpu"), checkpoint_path=ckpt,
    )
    assert ckpt.exists()
    assert meta1["final"]["val_l0"] <= 4.01
    assert meta1["final"]["val_fvu"] < 0.45

    # Resume for 50 more steps from saved checkpoint.
    sae2, meta2 = train_batchtopk_sae(
        x_tr, x_va, expansion_factor=2, k=4, steps=150, batch_size=128, lr=5e-3,
        seed=0, device=torch.device("cpu"), checkpoint_path=ckpt,
    )
    assert meta2["final"]["step"] == 150
    assert meta2["final"]["val_fvu"] <= meta1["final"]["val_fvu"] + 0.05
    # Verify unit-norm decoder atoms.
    norms = sae2.decoder.weight.detach().norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_statistical_helpers_invariants() -> None:
    """Verify Holm-Bonferroni ordering, Gini bounds, permutation p-value, and trajectory aggregation."""
    adj = holm_bonferroni([0.001, 0.02, 0.5])
    assert adj[0] == 0.003
    assert adj[1] == 0.04
    assert adj[2] == 0.5

    assert abs(gini_coefficient([1.0, 1.0, 1.0, 1.0])) < 1e-9
    assert gini_coefficient([0.0] * 19 + [100.0]) > 0.90

    perm = permutation_test_against_controls(target_effect=5.0, control_effects=np.linspace(-0.5, 0.5, 30))
    assert perm["p_value"] == 1.0 / 31.0
    assert perm["z_score"] > 10.0

    ids, means = aggregate_by_trajectory([1.0, 3.0, 10.0, 20.0], [5, 5, 2, 2])
    assert ids == [2, 5]
    assert means == [15.0, 2.0]

    ci = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=2000, seed=0)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]
