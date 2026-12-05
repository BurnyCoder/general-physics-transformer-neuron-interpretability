"""
Exact fluid-mechanics physical observables and active-channel GPhyT loss metrics.

Global context:
    Computes 25 objective patch-aligned (`4 x 16 x 8`) and global physical
    observables directly from GPhyT's 5-channel fields `[p, rho, T, u_x, u_y]`
    so neuron selectivity, symbolic detection rules, and causal steering shifts
    are grounded in exact continuum-physics quantities rather than subjective
    visual impressions. Also mirrors GPhyT's active-channel NMSE/VMSE losses.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F

OBSERVABLE_NAMES: Tuple[str, ...] = (
    "pressure",
    "density",
    "temperature",
    "vel_x",
    "vel_y",
    "speed",
    "kinetic_energy",
    "vorticity",
    "abs_vorticity",
    "enstrophy",
    "divergence",
    "abs_divergence",
    "shear_strain",
    "q_criterion",
    "grad_pressure",
    "grad_density",
    "compression",
    "shock_index",
    "buoyancy_flux",
    "vertical_strat",
    "temporal_rate",
    "high_freq_energy",
    "boundary_proximity",
    "coord_y",
    "coord_t",
)

# 11 primary physical targets screened for causal single-neuron steering (Pillar 3).
STEERING_TARGET_OBSERVABLES: Tuple[str, ...] = (
    "kinetic_energy",
    "enstrophy",
    "vorticity",
    "abs_divergence",
    "shock_index",
    "grad_pressure",
    "temporal_rate",
    "buoyancy_flux",
    "vel_x",
    "vel_y",
    "high_freq_energy",
)


def _central_diff_xy(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute central spatial finite differences `(df/dx, df/dy)` on `(..., X, Y)` in model-grid units.

    Local explanation:
        Per `FloWsnr/General-Physics-Transformer/gphyt/data/phys_dataset.py`
        lines 233-242 and The Well specification, tensor axis -2 (length 256)
        is the x-axis (aligned with `vel_x`, channel 3) and axis -1 (length
        128) is the y-axis (aligned with `vel_y`, channel 4). Uses replicate
        padding at domain edges and 0.5 central slope with unit grid spacing
        `dx = dy = 1` in GPhyT's resized `(256, 128)` normalized coordinate
        frame. Because Well datasets undergo per-channel `stats.yaml` z-score
        normalization (potentially anisotropic across `vel_x`/`vel_y`) and
        bilinear resizing to `(256, 128)`, derived differential observables
        are normalized model-coordinate physical pseudo-invariants rather than
        raw physical-unit PDE invariants.
    """
    orig_shape = field.shape
    f4 = field.reshape(-1, 1, orig_shape[-2], orig_shape[-1])
    # x-axis is dim -2 (first spatial dim, size 256 in GPhyT).
    px = F.pad(f4, (0, 0, 1, 1), mode="replicate")
    fx = 0.5 * (px[..., 2:, :] - px[..., :-2, :])
    # y-axis is dim -1 (second spatial dim, size 128 in GPhyT).
    py = F.pad(f4, (1, 1, 0, 0), mode="replicate")
    fy = 0.5 * (py[..., :, 2:] - py[..., :, :-2])
    return fx.reshape(orig_shape), fy.reshape(orig_shape)


def compute_pixel_observables(
    x: torch.Tensor,
    prev_frame: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute per-pixel physical observable maps `(B, T, X, Y)` from `(B, T, X, Y, 5)`.

    Global context:
        Channel & axis convention verbatim from GPhyT (`phys_dataset.py`, `model_eval.py`):
        `0=pressure, 1=density, 2=temperature, 3=vel_x (along dim -2), 4=vel_y (along dim -1)`.
    """
    x_f = x.float()
    b, t, nx, ny, _ = x_f.shape
    p = x_f[..., 0]
    rho = x_f[..., 1]
    temp = x_f[..., 2]
    ux = x_f[..., 3]
    uy = x_f[..., 4]

    speed = torch.sqrt(ux.pow(2) + uy.pow(2) + 1e-12)
    ke = 0.5 * (ux.pow(2) + uy.pow(2))

    dux_dx, dux_dy = _central_diff_xy(ux)
    duy_dx, duy_dy = _central_diff_xy(uy)
    dp_dx, dp_dy = _central_diff_xy(p)
    drho_dx, drho_dy = _central_diff_xy(rho)

    # Fluid-mechanics differential invariants on exact (X, Y) coordinates.
    vorticity = duy_dx - dux_dy
    abs_vorticity = vorticity.abs()
    enstrophy = 0.5 * vorticity.pow(2)
    divergence = dux_dx + duy_dy
    abs_divergence = divergence.abs()

    # Symmetric strain-rate Frobenius norm ||S||_F and Q-criterion (vortex vs strain).
    s_xy = 0.5 * (dux_dy + duy_dx)
    strain_sq = dux_dx.pow(2) + duy_dy.pow(2) + 2.0 * s_xy.pow(2)
    shear_strain = torch.sqrt(strain_sq + 1e-12)
    omega_sq = 0.5 * vorticity.pow(2)
    q_criterion = 0.5 * (omega_sq - strain_sq)

    grad_p = torch.sqrt(dp_dx.pow(2) + dp_dy.pow(2) + 1e-12)
    grad_rho = torch.sqrt(drho_dx.pow(2) + drho_dy.pow(2) + 1e-12)
    compression = F.relu(-divergence)
    shock_index = compression * grad_p

    buoyancy_flux = rho * uy
    vertical_strat = drho_dy

    # Temporal change rate ||dX/dt|| across frames (proxy for inferred dt step size).
    if t > 1:
        dt_diff = torch.zeros_like(x_f)
        dt_diff[:, 1:] = x_f[:, 1:] - x_f[:, :-1]
        dt_diff[:, 0] = x_f[:, 1] - x_f[:, 0]
        temporal_rate = torch.sqrt(dt_diff.pow(2).mean(dim=-1) + 1e-12)
    elif prev_frame is not None:
        dt_diff = x_f - prev_frame.float()
        temporal_rate = torch.sqrt(dt_diff.pow(2).mean(dim=-1) + 1e-12)
    else:
        temporal_rate = torch.zeros(b, t, nx, ny, device=x_f.device, dtype=x_f.dtype)

    # Local high-frequency Laplacian roughness energy (pixelwise proxy for spectral energy).
    lap_ux = _laplacian_2d(ux)
    lap_uy = _laplacian_2d(uy)
    lap_p = _laplacian_2d(p)
    high_freq_energy = lap_ux.pow(2) + lap_uy.pow(2) + lap_p.pow(2)

    # Spatial coordinates & wall/boundary proximity (1 at boundary, 0 at center).
    xx = torch.linspace(0.0, 1.0, nx, device=x_f.device, dtype=x_f.dtype).view(1, 1, nx, 1).expand(b, t, nx, ny)
    yy = torch.linspace(0.0, 1.0, ny, device=x_f.device, dtype=x_f.dtype).view(1, 1, 1, ny).expand(b, t, nx, ny)
    dist_x = torch.minimum(xx, 1.0 - xx) * 2.0
    dist_y = torch.minimum(yy, 1.0 - yy) * 2.0
    boundary_proximity = 1.0 - torch.minimum(dist_x, dist_y)
    coord_t = torch.linspace(0.0, 1.0, max(t, 1), device=x_f.device, dtype=x_f.dtype).view(1, t, 1, 1).expand(b, t, nx, ny)

    return {
        "pressure": p,
        "density": rho,
        "temperature": temp,
        "vel_x": ux,
        "vel_y": uy,
        "speed": speed,
        "kinetic_energy": ke,
        "vorticity": vorticity,
        "abs_vorticity": abs_vorticity,
        "enstrophy": enstrophy,
        "divergence": divergence,
        "abs_divergence": abs_divergence,
        "shear_strain": shear_strain,
        "q_criterion": q_criterion,
        "grad_pressure": grad_p,
        "grad_density": grad_rho,
        "compression": compression,
        "shock_index": shock_index,
        "buoyancy_flux": buoyancy_flux,
        "vertical_strat": vertical_strat,
        "temporal_rate": temporal_rate,
        "high_freq_energy": high_freq_energy,
        "boundary_proximity": boundary_proximity,
        "coord_y": yy,
        "coord_t": coord_t,
    }


def _laplacian_2d(field: torch.Tensor) -> torch.Tensor:
    """Discrete 5-point 2D Laplacian on `(..., H, W)` measuring local high-frequency energy."""
    orig_shape = field.shape
    f4 = field.reshape(-1, 1, orig_shape[-2], orig_shape[-1])
    pad = F.pad(f4, (1, 1, 1, 1), mode="replicate")
    lap = (
        pad[..., :-2, 1:-1]
        + pad[..., 2:, 1:-1]
        + pad[..., 1:-1, :-2]
        + pad[..., 1:-1, 2:]
        - 4.0 * f4
    )
    return lap.reshape(orig_shape)


def compute_patch_observables(
    x: torch.Tensor,
    patch_size: Tuple[int, int, int] = (1, 16, 16),
) -> torch.Tensor:
    """Aggregate all 25 observables into GPhyT token patch grid `(B, T_p, H_p, W_p, 25)`.

    Local explanation:
        Uses `avg_pool2d` over each `16 x 16` spatial patch (matching GPhyT's
        non-overlapping `LinearTokenizer`) so patch `(t, hp, wp)` aligns 1-to-1
        with token `(t, hp, wp)` in every Transformer MLP layer.
    """
    obs_maps = compute_pixel_observables(x)
    pt, ph, pw = patch_size
    if pt != 1:
        raise ValueError(f"Only temporal patch_size=1 supported; got {patch_size}")
    b, t, h, w = next(iter(obs_maps.values())).shape
    stacked = torch.stack([obs_maps[k] for k in OBSERVABLE_NAMES], dim=2)  # (B, T, 25, H, W)
    pooled = F.avg_pool2d(stacked.reshape(b * t, len(OBSERVABLE_NAMES), h, w), kernel_size=(ph, pw), stride=(ph, pw))
    hp, wp = pooled.shape[-2], pooled.shape[-1]
    return pooled.reshape(b, t, len(OBSERVABLE_NAMES), hp, wp).permute(0, 1, 3, 4, 2).contiguous()


def compute_global_observable_scalars(
    pred_frame: torch.Tensor,
    last_input_frame: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute differentiable scalar summaries `(B,)` for gradient screening and steering eval.

    Global context:
        Every returned tensor stays attached to PyTorch's autograd graph so
        `steering.py` can backpropagate `d Phi / d a_{L,n}` directly from a
        predicted next physics frame `pred_frame` of shape `(B, 1, H, W, 5)`.
    """
    obs = compute_pixel_observables(pred_frame, prev_frame=last_input_frame)
    scalars: Dict[str, torch.Tensor] = {}
    for name in STEERING_TARGET_OBSERVABLES:
        scalars[name] = obs[name].mean(dim=(1, 2, 3))
    return scalars


def compute_physics_losses(
    pred: torch.Tensor,
    target: torch.Tensor,
    active_channels: Optional[Iterable[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute per-sample official GPhyT per-channel MSE, NMSE, and VRMSE over active channels.

    Local explanation:
        Exactly matches vendored `FloWsnr/General-Physics-Transformer/gphyt/models/transformer/loss_fns.py`
        (`MSELoss`, `NMSELoss`, `RVMSELoss`) and `gphyt/train/model_eval.py` lines 374-382:
          - Reduces spatial and temporal axes `dims = (1, 2, 3)` per channel first
            (with `+ 1e-6` denominator stability matching `NMSELoss` and `VMSELoss`),
          - Then averages across active physical channels (`dim=-1`) to produce a
            per-sample `(B,)` metric.
        Also returns `nmse_pooled` and `vrmse_pooled` (channel-pooled reductions)
        for transparent backward comparison with earlier pre-audit runs.
    """
    p = pred.float()
    t = target.float()
    if active_channels is not None:
        idx = list(active_channels)
        p = p[..., idx]
        t = t[..., idx]

    # Spatial+temporal axes `(1, ..., ndim-2)` preserving batch (dim 0) and channel (dim -1).
    st_dims = tuple(range(1, p.ndim - 1))
    residuals_sq = (p - t).pow(2)

    # Official GPhyT per-channel MSE, NMSE, and VRMSE averaged across active channels.
    mse_ch = residuals_sq.mean(dim=st_dims)  # (B, C)
    mse = mse_ch.mean(dim=-1)  # (B,)

    target_power_ch = t.pow(2).mean(dim=st_dims) + 1e-6  # (B, C)
    nmse = (mse_ch / target_power_ch).mean(dim=-1)  # (B,)

    # Match `VMSELoss` (`torch.std(target, dim=(1,2,3))**2 + 1e-6`) and `RVMSELoss` (`sqrt` per channel then mean).
    target_var_ch = t.std(dim=st_dims).pow(2) + 1e-6  # (B, C)
    vrmse = torch.sqrt((mse_ch / target_var_ch).clamp_min(1e-12)).mean(dim=-1)  # (B,)

    # Legacy channel-pooled reductions retained for audit traceability.
    all_dims = tuple(range(1, p.ndim))
    mse_pooled = residuals_sq.mean(dim=all_dims)
    nmse_pooled = mse_pooled / (t.pow(2).mean(dim=all_dims) + 1e-6)
    vrmse_pooled = torch.sqrt((mse_pooled / (t.var(dim=all_dims, unbiased=False) + 1e-6)).clamp_min(1e-12))

    return {
        "mse": mse,
        "nmse": nmse,
        "vrmse": vrmse,
        "nmse_pooled": nmse_pooled,
        "vrmse_pooled": vrmse_pooled,
    }
