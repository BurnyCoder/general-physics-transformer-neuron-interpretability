"""Unit tests for continuum-physics observables and active-channel loss computations."""

from __future__ import annotations

import torch

from gphyt_interp.data_loader import SyntheticPhysicsGenerator
from gphyt_interp.observables import (
    OBSERVABLE_NAMES,
    compute_global_observable_scalars,
    compute_patch_observables,
    compute_physics_losses,
    compute_pixel_observables,
)


def test_lamb_oseen_vortex_has_positive_vorticity_and_near_zero_divergence() -> None:
    """Analytical Lamb-Oseen vortex must exhibit strong positive core vorticity and tiny divergence."""
    gen = SyntheticPhysicsGenerator(height=128, width=64, n_steps=4)
    vortex = gen.lamb_oseen_vortex(circulation=2.0, core_radius=0.22).unsqueeze(0)  # (1, 4, 128, 64, 5)
    obs = compute_pixel_observables(vortex)

    # Interior slice avoids boundary stencil edge effects.
    vort_interior = obs["vorticity"][0, 0, 16:-16, 16:-16]
    div_interior = obs["abs_divergence"][0, 0, 16:-16, 16:-16]
    assert vort_interior.max().item() > 0.05
    # Divergence of an exact Lamb-Oseen vortex is analytically 0 (finite-diff truncation << peak vorticity).
    assert div_interior.mean().item() < 0.05 * vort_interior.max().item()


def test_planar_shock_triggers_compression_and_pressure_gradient() -> None:
    """Planar shock stimulus must yield high shock_index and grad_pressure relative to uniform flow."""
    gen = SyntheticPhysicsGenerator(height=64, width=32, n_steps=4)
    shock = gen.planar_shock(jump=3.0, speed=0.5).unsqueeze(0)
    uniform = torch.zeros_like(shock)
    obs_shock = compute_pixel_observables(shock)
    obs_unif = compute_pixel_observables(uniform)

    assert obs_shock["grad_pressure"].mean().item() > obs_unif["grad_pressure"].mean().item() + 1e-3
    assert obs_shock["shock_index"].max().item() > 1e-3


def test_patch_observables_shape_and_active_channel_losses() -> None:
    """Patch observables must align 1-to-1 with GPhyT token grid; active-channel masking must ignore padded channels."""
    x = torch.randn(2, 4, 32, 16, 5)
    patches = compute_patch_observables(x, patch_size=(1, 16, 16))
    assert patches.shape == (2, 4, 2, 1, len(OBSERVABLE_NAMES))

    scalars = compute_global_observable_scalars(x[:, -1:], last_input_frame=x[:, -2:-1])
    assert "kinetic_energy" in scalars and scalars["kinetic_energy"].shape == (2,)

    # Corrupt inactive channel 2 only -> active channels (0, 3, 4) loss must remain identically 0!
    pred = x[:, -1:].clone()
    target = x[:, -1:].clone()
    pred[..., 2] += 100.0
    losses_active = compute_physics_losses(pred, target, active_channels=(0, 3, 4))
    assert losses_active["mse"].max().item() < 1e-10
    losses_all = compute_physics_losses(pred, target, active_channels=None)
    assert losses_all["mse"].min().item() > 100.0


def test_compute_physics_losses_matches_official_vendored_gphyt_losses() -> None:
    """Per-channel MSE, NMSE, and VRMSE must match vendored official `gphyt.models.transformer.loss_fns` to <1e-6."""
    from gphyt_interp.config import ensure_gphyt_on_path

    ensure_gphyt_on_path()
    from gphyt.models.transformer.loss_fns import MSELoss, NMSELoss, RVMSELoss

    torch.manual_seed(123)
    # Create anisotropic channel scales (like real multi-physics fields) so pooled vs per-channel differ sharply!
    pred = torch.randn(3, 2, 16, 8, 5)
    target = torch.randn(3, 2, 16, 8, 5)
    scale = torch.tensor([0.05, 10.0, 1.0, 0.2, 5.0]).view(1, 1, 1, 1, 5)
    pred = pred * scale + 0.1
    target = target * scale

    active = (0, 1, 3, 4)
    ours = compute_physics_losses(pred, target, active_channels=active)

    p_act = pred[..., list(active)]
    t_act = target[..., list(active)]
    ref_mse = MSELoss(return_scalar=False)(p_act, t_act).squeeze(1).squeeze(1).squeeze(1).mean(dim=-1)
    ref_nmse = NMSELoss(return_scalar=False)(p_act, t_act).squeeze(1).squeeze(1).squeeze(1).mean(dim=-1)
    ref_vrmse = RVMSELoss(return_scalar=False)(p_act, t_act).squeeze(1).squeeze(1).squeeze(1).mean(dim=-1)

    assert torch.allclose(ours["mse"], ref_mse, atol=1e-6, rtol=1e-5)
    assert torch.allclose(ours["nmse"], ref_nmse, atol=1e-6, rtol=1e-5)
    assert torch.allclose(ours["vrmse"], ref_vrmse, atol=1e-6, rtol=1e-5)
    # Verify legacy pooled metric is distinct on anisotropic channel scales.
    assert not torch.allclose(ours["nmse"], ours["nmse_pooled"], rtol=1e-2)
