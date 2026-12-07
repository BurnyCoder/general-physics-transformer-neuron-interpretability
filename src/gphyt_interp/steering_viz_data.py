"""
Genuine multi-alpha GPhyT-XL steering sweep collector and compact web-pack exporter.

Global context:
    Records authentic forward-pass rollouts of `GPhyT-XL` across an extended
    13-point steering-scalar ladder (`alphas` from -12 sigma to +12 sigma) plus
    exact residual-norm-matched random-neuron controls and localized 2x2 patch
    interventions at every alpha. Persists raw high-precision `.npz` sweeps under
    `results/` and deterministically exports compact gzipped binary + lossless
    JSON packs under `site/data/steering/` for the zero-backend interactive
    GitHub Pages Steering Lab.
"""

from __future__ import annotations

import gc
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gphyt_interp.census import compute_direct_field_lens
from gphyt_interp.config import CHANNEL_NAMES, InterpConfig
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.logging_utils import setup_run_logger
from gphyt_interp.model_loader import load_gphyt_model
from gphyt_interp.observables import (
    STEERING_TARGET_OBSERVABLES,
    compute_global_observable_scalars,
)
from gphyt_interp.viz_metadata import (
    AUDITED_OPERATING_ALPHA,
    DEFAULT_SWEEP_ALPHAS,
    describe_neuron_polarity,
    extract_observable_2d_field,
    extract_structure_2d_field,
    get_featured_neuron_entry,
    get_observable_guide,
    get_scene_guide,
    list_planned_sweep_jobs,
    make_pack_id,
)


def _sanitize_json_strict(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC 8259 browser JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json_strict(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_strict(v) for v in obj]
    return obj


def _downsample_2d(field_txy: np.ndarray, out_xy: Tuple[int, int]) -> np.ndarray:
    """Area-average downsample `(..., X, Y)` field to `(..., out_x, out_y)` cleanly."""
    arr = np.asarray(field_txy, dtype=np.float32)
    orig_prefix = arr.shape[:-2]
    nx, ny = arr.shape[-2], arr.shape[-1]
    ox, oy = out_xy
    if (nx, ny) == (ox, oy):
        return arr
    t = torch.from_numpy(arr.reshape(-1, 1, nx, ny))
    resized = F.interpolate(t, size=(ox, oy), mode="area")
    return resized.numpy().reshape(*orig_prefix, ox, oy).astype(np.float32)


def _quantize_int8_symmetric(arr: np.ndarray, scale: float) -> np.ndarray:
    """Symmetric `int8` quantization mapping `[-scale, +scale]` into `[-127, +127]` with exact 0 -> 0."""
    s = max(float(scale), 1e-8)
    q = np.rint(np.clip(arr / s, -1.0, 1.0) * 127.0)
    return q.astype(np.int8)


def _quantize_uint8_range(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Linear `uint8` quantization mapping `[vmin, vmax]` into `[0, 255]`."""
    span = max(float(vmax - vmin), 1e-8)
    q = np.rint(np.clip((arr - vmin) / span, 0.0, 1.0) * 255.0)
    return q.astype(np.uint8)


def _build_center_patch_mask(
    model: nn.Module,
    layer: int,
    x0: torch.Tensor,
    patch_xy: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Construct a `2x2` spatial token mask `(1, Tp, Hp, Wp, 1)` plus pixel-coordinate metadata.

    Local explanation:
        Follows the exact patch-centering convention in `steering.py` lines 525-535.
        When `patch_xy=(px_norm, py_norm)` in `[0, 1]^2` is supplied (for live interactive
        click-to-steer), centers the 2x2 patch at that normalized `(x, y)` coordinate.
    """
    with temporary_hooks(model) as hm:
        cache = hm.record_mlp_activations(layers=[layer], to_cpu=True)
        _ = model(x0)
    _, tp, hp, wp, _ = cache["post"][layer].shape
    nx, ny = int(x0.shape[2]), int(x0.shape[3])
    patch_x = nx // hp
    patch_y = ny // wp

    if patch_xy is None:
        cx_tok, cy_tok = hp // 2, wp // 2
    else:
        cx_tok = int(np.clip(round(float(patch_xy[0]) * hp), 1, max(1, hp - 1)))
        cy_tok = int(np.clip(round(float(patch_xy[1]) * wp), 1, max(1, wp - 1)))

    x_lo, x_hi = max(0, cx_tok - 1), min(hp, cx_tok + 1)
    y_lo, y_hi = max(0, cy_tok - 1), min(wp, cy_tok + 1)

    mask = torch.zeros((1, tp, hp, wp, 1), dtype=torch.float32)
    mask[:, :, x_lo:x_hi, y_lo:y_hi, :] = 1.0

    # Pixel coordinates of the 2x2 steered patch and 4x4 propagation halo.
    patch_box = {
        "x0": int(x_lo * patch_x),
        "x1": int(x_hi * patch_x),
        "y0": int(y_lo * patch_y),
        "y1": int(y_hi * patch_y),
        "halo_x0": int(max(0, (x_lo - 1) * patch_x)),
        "halo_x1": int(min(nx, (x_hi + 1) * patch_x)),
        "halo_y0": int(max(0, (y_lo - 1) * patch_y)),
        "halo_y1": int(min(ny, (y_hi + 1) * patch_y)),
        "nx": nx,
        "ny": ny,
    }
    return mask, patch_box


@torch.inference_mode()
def collect_multi_alpha_steering_sweep(
    model: nn.Module,
    win: TrajectoryWindow,
    layer: int,
    neuron_idx: int,
    neuron_std: float,
    target_observable: str,
    device: torch.device,
    dtype: torch.dtype,
    alphas: Sequence[float] = DEFAULT_SWEEP_ALPHAS,
    rollout_steps: int = 10,
    lens_stamp: Optional[np.ndarray] = None,
    base_rollout_cache: Optional[np.ndarray] = None,
    out_npz_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run genuine multi-alpha GPhyT rollouts + norm-matched random controls + localized 2x2 sweeps.

    Global context:
        Every frame saved for every `alpha` in `alphas` is a real autoregressive
        forward pass of the locked model (`GPhyT-XL` in `bfloat16`), never linear
        interpolation. Also computes exact lossless `float32` scalar time-series
        and stability diagnostics (`is_finite`, `max_abs_ratio`) so downstream
        visualizers transparently flag high-alpha saturation if it occurs.
    """
    alphas_arr = np.asarray([float(a) for a in alphas], dtype=np.float32)
    zero_matches = np.where(np.abs(alphas_arr) < 1e-9)[0]
    if len(zero_matches) == 0:
        raise ValueError("`alphas` must include 0.0 as the unsteered reference baseline.")
    zero_idx = int(zero_matches[0])

    _, _, _, down_lin = get_mlp_modules(model, layer)
    w_down = down_lin.weight.detach().float()
    d_mlp = int(w_down.shape[1])
    # Same deterministic norm-matched random control convention as `experiments._save_steering_rollout_artifact`.
    ctrl_n = int((neuron_idx + 137) % d_mlp)
    norm_ratio = float(w_down[:, neuron_idx].norm().item()) / (float(w_down[:, ctrl_n].norm().item()) + 1e-12)

    x0 = win.x.unsqueeze(0).to(device=device, dtype=dtype)
    nx, ny = int(win.x.shape[1]), int(win.x.shape[2])
    steps = max(1, min(int(rollout_steps), int(win.y.shape[0]) if win.y.ndim == 4 else int(rollout_steps)))
    last_inp_np = win.x[-1].detach().float().cpu().numpy()  # (X, Y, 5)
    gt_np = win.y[:steps].detach().float().cpu().numpy()  # (T, X, Y, 5)

    if lens_stamp is None:
        lens_all = compute_direct_field_lens(model, layer)
        lens_stamp = lens_all[neuron_idx].numpy().astype(np.float32)

    spatial_mask, patch_box = _build_center_patch_mask(model, layer, x0, patch_xy=None)

    def _roll_frames(setup_fn, n_steps: int) -> np.ndarray:
        x_ar = x0.clone()
        frames: List[np.ndarray] = []
        with temporary_hooks(model) as hm:
            if setup_fn is not None:
                setup_fn(hm)
            for _ in range(n_steps):
                yn = model(x_ar)
                frames.append(yn[0, 0].detach().float().cpu().numpy())
                x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
        return np.stack(frames, axis=0).astype(np.float32)

    def _roll_local_t1_t3(delta_val: float) -> np.ndarray:
        """Apply localized 2x2 steering at step 1 only, then propagate 2 unsteered steps (t=1, t=3)."""
        x_ar = x0.clone()
        out_t1 = None
        out_t3 = None
        for sk in range(3):
            if sk == 0 and abs(delta_val) > 1e-12:
                with temporary_hooks(model) as hm:
                    hm.intervene_steer_neurons(layer, [neuron_idx], [delta_val], mode="add", spatial_mask=spatial_mask)
                    yn = model(x_ar)
            else:
                yn = model(x_ar)
            if sk == 0:
                out_t1 = yn[0, 0].detach().float().cpu().numpy()
            if sk == 2:
                out_t3 = yn[0, 0].detach().float().cpu().numpy()
            x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
        return np.stack([out_t1, out_t3], axis=0).astype(np.float32)

    # 1. Base (alpha=0) rollout (reusable across neurons on the same scene!).
    if base_rollout_cache is not None and base_rollout_cache.shape[0] >= steps:
        base_frames = base_rollout_cache[:steps].astype(np.float32)
    else:
        base_frames = _roll_frames(None, steps)

    base_max_abs = max(float(np.abs(base_frames).max()), 1e-3)
    base_obs_2d = extract_observable_2d_field(base_frames, target_observable, prev_frame=last_inp_np)  # (T, X, Y)
    gt_obs_2d = extract_observable_2d_field(gt_np, target_observable, prev_frame=last_inp_np)
    base_struct_2d = extract_structure_2d_field(base_frames, win.dataset_name)
    init_struct_2d = extract_structure_2d_field(last_inp_np, win.dataset_name)

    # Compute exact all-observable baseline scalars at t=0 (step 1) and t=min(4, T-1) (step 5) for specificity bars.
    t_mid = min(4, steps - 1)
    base_t1_t = torch.from_numpy(base_frames[0:1])[None, ...]
    prev_t1_t = torch.from_numpy(last_inp_np[None, None, ...])
    base_all_t1 = {
        k: float(v.item()) for k, v in compute_global_observable_scalars(base_t1_t, last_input_frame=prev_t1_t).items()
    }
    base_tm_t = torch.from_numpy(base_frames[t_mid : t_mid + 1])[None, ...]
    prev_tm_t = torch.from_numpy(base_frames[t_mid - 1 : t_mid])[None, ...] if t_mid > 0 else prev_t1_t
    base_all_tm = {
        k: float(v.item()) for k, v in compute_global_observable_scalars(base_tm_t, last_input_frame=prev_tm_t).items()
    }

    # Pixelwise RMS scale per observable on base rollout (matching `steering.py` scale-free specificity).
    obs_rms_scales: Dict[str, float] = {}
    for k_obs in STEERING_TARGET_OBSERVABLES:
        f_k = extract_observable_2d_field(base_frames, k_obs, prev_frame=last_inp_np)
        obs_rms_scales[k_obs] = max(float(np.sqrt(np.mean(f_k**2))), 1e-3)

    n_a = len(alphas_arr)
    steered_obs_2d = np.zeros((n_a, steps, nx, ny), dtype=np.float32)
    ctrl_obs_2d = np.zeros((n_a, steps, nx, ny), dtype=np.float32)
    local_obs_2d = np.zeros((n_a, 2, nx, ny), dtype=np.float32)
    steered_vel = np.zeros((n_a, steps, nx, ny, 2), dtype=np.float32)
    steered_struct_2d = (
        np.zeros((n_a, steps, nx, ny), dtype=np.float32) if target_observable == "temporal_rate" else None
    )

    is_finite_arr = np.ones(n_a, dtype=bool)
    max_abs_ratio_arr = np.ones(n_a, dtype=np.float32)
    all_obs_shifts_t1: List[Dict[str, float]] = []
    all_obs_shifts_tm: List[Dict[str, float]] = []

    for ai, alpha_f in enumerate(alphas_arr.tolist()):
        if abs(alpha_f) < 1e-9:
            s_frames = base_frames
            c_frames = base_frames
            l_frames = np.stack([base_frames[0], base_frames[min(2, steps - 1)]], axis=0)
        else:
            delta_n = float(alpha_f * neuron_std)
            delta_c = float(delta_n * norm_ratio)
            s_frames = _roll_frames(
                lambda hm, d=delta_n: hm.intervene_steer_neurons(layer, [neuron_idx], [d], mode="add"),
                steps,
            )
            c_frames = _roll_frames(
                lambda hm, d=delta_c: hm.intervene_steer_neurons(layer, [ctrl_n], [d], mode="add"),
                steps,
            )
            l_frames = _roll_local_t1_t3(delta_n)

        fin = bool(np.isfinite(s_frames).all() and np.isfinite(c_frames).all())
        is_finite_arr[ai] = fin
        if fin:
            max_abs_ratio_arr[ai] = float(np.abs(s_frames).max() / base_max_abs)
        else:
            max_abs_ratio_arr[ai] = float("inf")
            s_frames = np.nan_to_num(s_frames, nan=0.0, posinf=0.0, neginf=0.0)
            c_frames = np.nan_to_num(c_frames, nan=0.0, posinf=0.0, neginf=0.0)
            l_frames = np.nan_to_num(l_frames, nan=0.0, posinf=0.0, neginf=0.0)

        steered_obs_2d[ai] = extract_observable_2d_field(s_frames, target_observable, prev_frame=last_inp_np)
        ctrl_obs_2d[ai] = extract_observable_2d_field(c_frames, target_observable, prev_frame=last_inp_np)
        # Local t=1 uses last_inp_np as prev; local t=3 uses step-2 base frame approximation if temporal_rate.
        local_obs_2d[ai, 0] = extract_observable_2d_field(l_frames[0], target_observable, prev_frame=last_inp_np)
        prev_l3 = base_frames[1] if steps > 1 else last_inp_np
        local_obs_2d[ai, 1] = extract_observable_2d_field(l_frames[1], target_observable, prev_frame=prev_l3)
        steered_vel[ai] = s_frames[..., 3:5]
        if steered_struct_2d is not None:
            steered_struct_2d[ai] = extract_structure_2d_field(s_frames, win.dataset_name)

        # Record all-observable normalized shifts at t=1 and t=t_mid for live specificity breakdown.
        s_t1_t = torch.from_numpy(s_frames[0:1])[None, ...]
        sc_t1 = compute_global_observable_scalars(s_t1_t, last_input_frame=prev_t1_t)
        all_obs_shifts_t1.append(
            {k: float((float(sc_t1[k].item()) - base_all_t1[k]) / obs_rms_scales[k]) for k in STEERING_TARGET_OBSERVABLES}
        )
        s_tm_t = torch.from_numpy(s_frames[t_mid : t_mid + 1])[None, ...]
        prev_stm_t = torch.from_numpy(s_frames[t_mid - 1 : t_mid])[None, ...] if t_mid > 0 else prev_t1_t
        sc_tm = compute_global_observable_scalars(s_tm_t, last_input_frame=prev_stm_t)
        all_obs_shifts_tm.append(
            {k: float((float(sc_tm[k].item()) - base_all_tm[k]) / obs_rms_scales[k]) for k in STEERING_TARGET_OBSERVABLES}
        )

    # Exact spatial-mean time-series across all (alpha, t) for lossless plotting & JSON export.
    steered_means = steered_obs_2d.mean(axis=(2, 3)).astype(np.float32)  # (n_a, T)
    ctrl_means = ctrl_obs_2d.mean(axis=(2, 3)).astype(np.float32)  # (n_a, T)
    base_means = base_obs_2d.mean(axis=(1, 2)).astype(np.float32)  # (T,)
    gt_means = gt_obs_2d.mean(axis=(1, 2)).astype(np.float32)  # (T,)

    meta = {
        "pack_id": make_pack_id(layer, neuron_idx, target_observable, win.dataset_name),
        "dataset": win.dataset_name,
        "trajectory_id": int(win.trajectory_id),
        "time_idx": int(win.time_idx),
        "layer": int(layer),
        "neuron": int(neuron_idx),
        "ctrl_neuron": ctrl_n,
        "observable": target_observable,
        "neuron_std": float(neuron_std),
        "alphas": [float(a) for a in alphas_arr.tolist()],
        "zero_alpha_idx": zero_idx,
        "rollout_steps": steps,
        "patch_box": patch_box,
        "is_finite": [bool(x) for x in is_finite_arr.tolist()],
        "max_abs_ratio": [float(x) for x in max_abs_ratio_arr.tolist()],
        "obs_rms_scales": obs_rms_scales,
        "all_obs_norm_shifts_t1": all_obs_shifts_t1,
        "all_obs_norm_shifts_t5": all_obs_shifts_tm,
    }

    arrays_to_save: Dict[str, Any] = {
        "alphas": alphas_arr,
        "base_obs": base_obs_2d,
        "gt_obs": gt_obs_2d,
        "steered_obs": steered_obs_2d,
        "ctrl_obs": ctrl_obs_2d,
        "local_obs": local_obs_2d,
        "steered_vel": steered_vel,
        "base_struct": base_struct_2d,
        "init_struct": init_struct_2d,
        "direct_field_lens": lens_stamp.astype(np.float32),
        "steered_means": steered_means,
        "ctrl_means": ctrl_means,
        "base_means": base_means,
        "gt_means": gt_means,
        "meta": np.array(json.dumps(meta)),
    }
    if steered_struct_2d is not None:
        arrays_to_save["steered_struct"] = steered_struct_2d

    if out_npz_path is not None:
        out_npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_npz_path.with_name(out_npz_path.stem + "_tmp.npz")
        np.savez_compressed(tmp_path, **arrays_to_save)
        tmp_path.replace(out_npz_path)

    return {"meta": meta, "base_frames": base_frames, "arrays": arrays_to_save}


def export_web_steering_pack(
    sweep_npz_path: Path,
    verified_neuron_meta: Optional[Dict[str, Any]],
    out_dir: Path,
    vis_xy: Tuple[int, int] = (128, 64),
    quiver_xy: Tuple[int, int] = (24, 12),
    hist_bins: int = 40,
) -> Dict[str, Any]:
    """Export one `results/sweep_*.npz` into a compact gzipped binary + lossless JSON web pack.

    Local explanation:
        Stores `base_obs` in exact `float32` (tiny: ~320 KB for 10x64x128) and stores
        `steered_deltas` and `ctrl_deltas` in per-alpha-scaled `int8` sharing the EXACT
        same `delta_scale[a]` per alpha. Thus:
          - Reconstructed `steered = base + delta` has exact visual consistency and full
            8-bit dynamic range even at subtle alpha=+/-1..2 sigma;
          - Steered and Random Control share identical scale at every alpha (zero graph crime);
          - All displayed numbers, time-series, dose curves, histograms, and specificity
            breakdowns are stored in lossless `float32` inside `{pack_id}.json`.
        Arrays in the binary buffer are transposed to `(..., Y, X)` with `y=0` at bottom
        so the browser can index directly `[y * nx + x]`.
    """
    data = np.load(sweep_npz_path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    pack_id = str(meta["pack_id"])
    obs = str(meta["observable"])
    dataset = str(meta["dataset"])
    layer = int(meta["layer"])
    neuron = int(meta["neuron"])
    alphas = [float(a) for a in meta["alphas"]]
    zero_idx = int(meta["zero_alpha_idx"])
    n_a = len(alphas)

    base_obs = np.asarray(data["base_obs"], dtype=np.float32)  # (T, X, Y)
    steered_obs = np.asarray(data["steered_obs"], dtype=np.float32)  # (A, T, X, Y)
    ctrl_obs = np.asarray(data["ctrl_obs"], dtype=np.float32)  # (A, T, X, Y)
    local_obs = np.asarray(data["local_obs"], dtype=np.float32)  # (A, 2, X, Y)
    steered_vel = np.asarray(data["steered_vel"], dtype=np.float32)  # (A, T, X, Y, 2)
    has_struct = "steered_struct" in data.files
    lens_stamp = np.asarray(data["direct_field_lens"], dtype=np.float32)  # (16, 16, 5)
    steps = int(base_obs.shape[0])

    # Downsample to visual display grid `(ox, oy)` then transpose last two axes to `(oy, ox)` = `(Y, X)`.
    ox, oy = vis_xy
    qx, qy = quiver_xy

    base_vis = np.swapaxes(_downsample_2d(base_obs, vis_xy), -2, -1).copy()  # (T, Y, X)
    steered_vis = np.swapaxes(_downsample_2d(steered_obs, vis_xy), -2, -1).copy()  # (A, T, Y, X)
    ctrl_vis = np.swapaxes(_downsample_2d(ctrl_obs, vis_xy), -2, -1).copy()  # (A, T, Y, X)
    local_vis = np.swapaxes(_downsample_2d(local_obs, vis_xy), -2, -1).copy()  # (A, 2, Y, X)

    # Exact deltas on the visual grid (A, T, Y, X).
    s_delta_vis = steered_vis - base_vis[None, ...]
    c_delta_vis = ctrl_vis - base_vis[None, ...]
    base_loc_ref = np.stack([base_vis[0], base_vis[min(2, steps - 1)]], axis=0)  # (2, Y, X)
    loc_delta_vis = local_vis - base_loc_ref[None, ...]

    # Robust display limits computed from base + audited +/-2 sigma (so strong alpha extremes don't wash out base!).
    guide = get_observable_guide(obs)
    aud_indices = [i for i, a in enumerate(alphas) if abs(a) <= 2.01]
    ref_pool = steered_vis[aud_indices].ravel() if aud_indices else base_vis.ravel()
    vmin = float(np.percentile(ref_pool, 2))
    vmax = float(np.percentile(ref_pool, 98))
    if guide["signed"]:
        vlim = max(abs(vmin), abs(vmax), 1e-4)
        vmin, vmax = -vlim, vlim
    else:
        vmin = max(0.0, vmin)
        vmax = max(vmax, vmin + 1e-4)

    # Shared per-alpha delta scale (shared between Steered and Norm-Matched Random Control -> fair visual comparison!).
    delta_scales: List[float] = []
    local_delta_scales: List[float] = []
    s_delta_q = np.zeros_like(s_delta_vis, dtype=np.int8)
    c_delta_q = np.zeros_like(c_delta_vis, dtype=np.int8)
    loc_delta_q = np.zeros_like(loc_delta_vis, dtype=np.int8)
    for ai in range(n_a):
        if ai == zero_idx:
            delta_scales.append(1e-6)
            local_delta_scales.append(1e-6)
            continue
        # Use 99.5th percentile across BOTH steered & random control so neither clips unfairly.
        sc_d = max(
            float(np.percentile(np.abs(s_delta_vis[ai]), 99.5)),
            float(np.percentile(np.abs(c_delta_vis[ai]), 99.5)),
            1e-6,
        )
        sc_l = max(float(np.percentile(np.abs(loc_delta_vis[ai]), 99.7)), 1e-6)
        delta_scales.append(sc_d)
        local_delta_scales.append(sc_l)
        s_delta_q[ai] = _quantize_int8_symmetric(s_delta_vis[ai], sc_d)
        c_delta_q[ai] = _quantize_int8_symmetric(c_delta_vis[ai], sc_d)
        loc_delta_q[ai] = _quantize_int8_symmetric(loc_delta_vis[ai], sc_l)

    # Downsampled velocity quiver grids `(A, T, qy, qx, 2)` — store base_u + per-alpha exact delta_u!
    ux_q = np.swapaxes(_downsample_2d(steered_vel[..., 0], quiver_xy), -2, -1)  # (A, T, qy, qx)
    uy_q = np.swapaxes(_downsample_2d(steered_vel[..., 1], quiver_xy), -2, -1)
    base_quiv = np.stack([ux_q[zero_idx], uy_q[zero_idx]], axis=-1).astype(np.float32)  # (T, qy, qx, 2)
    quiv_u_scale = max(float(np.percentile(np.abs(base_quiv), 99.0)), 1e-4)
    base_quiv_q = _quantize_int8_symmetric(base_quiv, quiv_u_scale)

    du_quiv = np.stack([ux_q - ux_q[zero_idx : zero_idx + 1], uy_q - uy_q[zero_idx : zero_idx + 1]], axis=-1)
    quiv_du_scales: List[float] = []
    du_quiv_q = np.zeros_like(du_quiv, dtype=np.int8)
    for ai in range(n_a):
        if ai == zero_idx:
            quiv_du_scales.append(1e-6)
            continue
        qs = max(float(np.percentile(np.abs(du_quiv[ai]), 99.0)), 1e-6)
        quiv_du_scales.append(qs)
        du_quiv_q[ai] = _quantize_int8_symmetric(du_quiv[ai], qs)

    # Optional structure contour field (`density` / `vel_x`) for `temporal_rate` plume-front motion trails!
    struct_vmin, struct_vmax = 0.0, 1.0
    struct_q = None
    init_struct_q = None
    if has_struct:
        st_full = np.swapaxes(_downsample_2d(np.asarray(data["steered_struct"], dtype=np.float32), vis_xy), -2, -1)
        init_st = np.swapaxes(_downsample_2d(np.asarray(data["init_struct"], dtype=np.float32), vis_xy), -2, -1)
        struct_vmin = float(np.percentile(st_full[zero_idx], 2))
        struct_vmax = float(np.percentile(st_full[zero_idx], 98))
        if struct_vmax <= struct_vmin + 1e-6:
            struct_vmax = struct_vmin + 1.0
        struct_q = _quantize_uint8_range(st_full, struct_vmin, struct_vmax)
        init_struct_q = _quantize_uint8_range(init_st, struct_vmin, struct_vmax)

    # Precompute lossless whole-tank histograms (`n_a x T x hist_bins`) on full-resolution `(256x128)` arrays!
    h_lo = float(np.percentile(base_obs, 1))
    h_hi = float(np.percentile(base_obs, 99))
    span_h = max(h_hi - h_lo, 1e-4)
    h_edges = np.linspace(h_lo - 0.15 * span_h, h_hi + 0.15 * span_h, hist_bins + 1, dtype=np.float32)
    h_centers = (0.5 * (h_edges[:-1] + h_edges[1:])).tolist()
    hist_steered = np.zeros((n_a, steps, hist_bins), dtype=np.float32)
    for ai in range(n_a):
        for ti in range(steps):
            cnt, _ = np.histogram(steered_obs[ai, ti].ravel(), bins=h_edges)
            hist_steered[ai, ti] = cnt.astype(np.float32) / max(float(cnt.sum()), 1.0)

    # Assemble self-describing binary blob (4-byte aligned segments).
    segments: List[Tuple[str, np.ndarray]] = [
        ("base_obs", base_vis.astype(np.float32)),
        ("steered_delta", s_delta_q),
        ("ctrl_delta", c_delta_q),
        ("local_delta", loc_delta_q),
        ("base_quiver", base_quiv_q),
        ("delta_quiver", du_quiv_q),
    ]
    if struct_q is not None and init_struct_q is not None:
        segments.append(("steered_struct", struct_q))
        segments.append(("init_struct", init_struct_q))

    chunks: List[bytes] = []
    layout: Dict[str, Dict[str, Any]] = {}
    offset = 0
    for name, arr in segments:
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        # Pad to 4-byte alignment so Float32Array views in JS never hit alignment errors.
        pad = (4 - (len(raw) % 4)) % 4
        chunks.append(raw + (b"\x00" * pad))
        layout[name] = {
            "dtype": str(arr_c.dtype),
            "shape": list(arr_c.shape),
            "byte_offset": offset,
            "byte_length": len(raw),
        }
        offset += len(raw) + pad

    blob = b"".join(chunks)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_gz_path = out_dir / f"{pack_id}.bin.gz"
    tmp_gz = bin_gz_path.with_name(bin_gz_path.name + ".tmp")
    # mtime=0 makes the gzip header deterministic, so re-running the generator on unchanged data
    # leaves the file byte-identical (https://docs.python.org/3/library/gzip.html#gzip.GzipFile).
    with gzip.GzipFile(tmp_gz, "wb", compresslevel=6, mtime=0) as fz:
        fz.write(blob)
    tmp_gz.replace(bin_gz_path)

    # Determine slope sign & polarity explainer from exact measured +/-2 sigma shifts.
    steered_means = np.asarray(data["steered_means"], dtype=np.float32)  # (A, T)
    ctrl_means = np.asarray(data["ctrl_means"], dtype=np.float32)
    base_means = np.asarray(data["base_means"], dtype=np.float32)
    gt_means = np.asarray(data["gt_means"], dtype=np.float32)
    pos2_idx = int(np.argmin([abs(a - AUDITED_OPERATING_ALPHA) for a in alphas]))
    slope_sign = float(steered_means[pos2_idx, 0] - base_means[0])
    if verified_neuron_meta and abs(verified_neuron_meta.get("operating_target_shift", 0.0)) > 0:
        slope_sign = float(verified_neuron_meta["operating_target_shift"])
    polarity = describe_neuron_polarity(obs, slope_sign)

    # Choose default visual demo alpha (strongest clean alpha with max_abs_ratio <= 2.5 and finite, else +5/+2).
    max_ratios = meta.get("max_abs_ratio", [1.0] * n_a)
    finites = meta.get("is_finite", [True] * n_a)
    clean_pos = [
        (alphas[i], i)
        for i in range(n_a)
        if alphas[i] >= 2.0 and finites[i] and max_ratios[i] <= 2.8
    ]
    # Prefer +5 or +8 for dramatic clarity while staying physically clean.
    preferred_demo = [a for a, _ in clean_pos if 4.5 <= a <= 8.5]
    default_demo_alpha = float(preferred_demo[-1]) if preferred_demo else (float(clean_pos[-1][0]) if clean_pos else 2.0)

    # Direct Field Lens summary.
    ch_energies = (lens_stamp**2).mean(axis=(0, 1))
    tot_e = float(ch_energies.sum()) + 1e-12
    dom_ch = int(np.argmax(ch_energies))
    lens_summary = {
        "dominant_channel": CHANNEL_NAMES[dom_ch],
        "dominant_pct": float(100.0 * ch_energies[dom_ch] / tot_e),
        "channel_pcts": {CHANNEL_NAMES[i]: float(100.0 * ch_energies[i] / tot_e) for i in range(len(CHANNEL_NAMES))},
        "dominant_stamp_yx": np.swapaxes(lens_stamp[..., dom_ch], 0, 1).tolist(),  # (16, 16)
    }

    # Extract audited H6 metrics if available.
    audited_stats: Dict[str, Any] = {}
    if verified_neuron_meta:
        rn = verified_neuron_meta.get("vs_random_neurons", {})
        rd = verified_neuron_meta.get("vs_random_directions", {})
        ood = (verified_neuron_meta.get("ood_transfer") or {}).get("vs_random_neurons", {})
        crit = verified_neuron_meta.get("criteria", {})
        # Audit 2026-12-06: these are the AMENDED post-hoc criteria (0/21 pass the literal preregistration);
        # "broadcast" is a post-hoc category that drops C4 and is not an H6 pass.
        verdict = (
            "Amended post-hoc pass (fails literal prereg)"
            if crit.get("passes_all_h6")
            else ("Post-hoc 'broadcast' category (not an H6 pass)" if crit.get("passes_h6_broadcast") else "Partial (fails amended criteria)")
        )
        audited_stats = {
            "rho": float(verified_neuron_meta.get("monotonicity_spearman_rho", 0.0)),
            "z_rn": float(rn.get("z_score", 0.0)),
            "z_rd": float(rd.get("z_score", 0.0)),
            "m_controls": int(rn.get("m", 30)),
            "p_perm": float(rn.get("p_value", 1.0)),
            "shapiro_p": float(rn.get("shapiro_p", float("nan"))),
            "control_p95": float(rn.get("control_p95", 0.0)),
            "specificity": float(verified_neuron_meta.get("operating_specificity_ratio", 0.0)),
            "control_specificity_p95": float(verified_neuron_meta.get("control_specificity_p95", 0.0)),
            "loc_step1_pct": float(100.0 * verified_neuron_meta.get("localized_patch_energy_frac", 0.0)),
            "loc_step3_pct": float(100.0 * verified_neuron_meta.get("localized_step3_energy_frac", 0.0)),
            "spatial_enrichment": float(verified_neuron_meta.get("spatial_enrichment", 1.0)),
            "ood_z": float(ood.get("z_score", float("nan"))) if ood else None,
            "verdict": verdict,
            "passes_strict_local": bool(crit.get("passes_all_h6", False)),
            "passes_broadcast": bool(crit.get("passes_h6_broadcast", False)),
            "audited_dose_curve": [
                {
                    "alpha": float(d["alpha"]),
                    "mean": float(d["target_shift_ci"]["mean"]),
                    "ci_low": float(d["target_shift_ci"]["ci_low"]),
                    "ci_high": float(d["target_shift_ci"]["ci_high"]),
                }
                for d in verified_neuron_meta.get("dose_curve", [])
            ],
        }

    featured = get_featured_neuron_entry(layer, neuron, obs) or {
        "nickname": f"L{layer} N{neuron} ({guide['layman_name']})",
        "short_tag": f"Layer {layer}",
        "category": audited_stats.get("verdict", "Verified Neuron"),
        "flagship": False,
        "summary_layman": polarity["alpha_pos_text"],
        "summary_expert": f"Layer {layer} Neuron {neuron} targeting {obs}.",
    }

    pack_json = {
        "pack_id": pack_id,
        "binary_file": bin_gz_path.name,
        "binary_bytes_gz": int(bin_gz_path.stat().st_size),
        "binary_bytes_raw": int(len(blob)),
        "layer": layer,
        "neuron": neuron,
        "ctrl_neuron": int(meta["ctrl_neuron"]),
        "observable": obs,
        "dataset": dataset,
        "featured": featured,
        "observable_guide": guide,
        "scene_guide": get_scene_guide(dataset),
        "polarity": polarity,
        "audited_stats": audited_stats,
        "grid": {
            "nx": ox,
            "ny": oy,
            "qx": qx,
            "qy": qy,
            "n_alphas": n_a,
            "n_steps": steps,
            "zero_alpha_idx": zero_idx,
            "audited_alpha": AUDITED_OPERATING_ALPHA,
            "default_demo_alpha": default_demo_alpha,
            "default_t_idx": min(4, steps - 1),
        },
        "alphas": alphas,
        "is_finite": finites,
        "max_abs_ratio": max_ratios,
        "patch_box": meta["patch_box"],
        "scales": {
            "field_vmin": vmin,
            "field_vmax": vmax,
            "delta_scales": delta_scales,
            "local_delta_scales": local_delta_scales,
            "quiver_u_scale": quiv_u_scale,
            "quiver_du_scales": quiv_du_scales,
            "has_struct": bool(has_struct),
            "struct_vmin": struct_vmin,
            "struct_vmax": struct_vmax,
        },
        "series": {
            "base_means": base_means.tolist(),
            "gt_means": gt_means.tolist(),
            "steered_means": steered_means.tolist(),
            "ctrl_means": ctrl_means.tolist(),
            "all_obs_norm_shifts_t1": meta.get("all_obs_norm_shifts_t1", []),
            "all_obs_norm_shifts_t5": meta.get("all_obs_norm_shifts_t5", []),
        },
        "histogram": {
            "centers": h_centers,
            "edges": h_edges.tolist(),
            "steered_densities": hist_steered.tolist(),
        },
        "lens": lens_summary,
        "binary_layout": layout,
    }

    json_path = out_dir / f"{pack_id}.json"
    tmp_json = json_path.with_name(json_path.name + ".tmp")
    tmp_json.write_text(
        json.dumps(_sanitize_json_strict(pack_json), separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    tmp_json.replace(json_path)

    return {
        "pack_id": pack_id,
        "layer": layer,
        "neuron": neuron,
        "observable": obs,
        "dataset": dataset,
        "nickname": featured["nickname"],
        "short_tag": featured["short_tag"],
        "category": featured["category"],
        "flagship": bool(featured.get("flagship", False)),
        "scene_short": get_scene_guide(dataset)["short_label"],
        "regime": get_scene_guide(dataset)["regime"],
        "layman_obs": guide["layman_name"],
        "z_rn": audited_stats.get("z_rn"),
        "ood_z": audited_stats.get("ood_z"),
        "verdict": audited_stats.get("verdict", ""),
        "default_demo_alpha": default_demo_alpha,
        "json_file": f"data/steering/{json_path.name}",
        "binary_kb_gz": round(bin_gz_path.stat().st_size / 1024.0, 1),
    }


def decode_web_steering_pack(json_path: Path) -> Dict[str, Any]:
    """Decode a `.json` + `.bin.gz` web steering pack back into NumPy arrays (used in tests & audits)."""
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    bin_path = json_path.parent / meta["binary_file"]
    with gzip.open(bin_path, "rb") as fz:
        raw = fz.read()

    arrays: Dict[str, np.ndarray] = {}
    for name, spec in meta["binary_layout"].items():
        buf = raw[spec["byte_offset"] : spec["byte_offset"] + spec["byte_length"]]
        arr = np.frombuffer(buf, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"]))
        arrays[name] = arr.copy()
    return {"meta": meta, "arrays": arrays}


def run_featured_steering_sweeps(
    cfg: InterpConfig,
    variant: str = "XL",
    dtype_name: str = "bfloat16",
    alphas: Sequence[float] = DEFAULT_SWEEP_ALPHAS,
    rollout_steps: int = 10,
    include_extra_scenes: bool = True,
) -> Dict[str, Any]:
    """Execute genuine multi-alpha GPhyT-XL sweeps for all featured neurons & scenes.

    Global context:
        Reads frozen `neuron_std` strictly from `results/run1_steering_verified_{variant}.json`
        and loads held-out midpoint test windows (in-distribution `rayleigh_benard` &
        `shear_flow`, plus the held-out OOD `turbulent_radiative_layer_2D`, absent from GPhyT training).
        Reuses the unsteered `base_frames` rollout per scene so all neurons on the same
        scene compare against the exact same baseline trajectory!
    """
    from gphyt_interp.pipeline import load_curated_splits, load_ood_all_windows

    cfg.ensure_dirs()
    logger = setup_run_logger(f"steering_sweeps_{variant}", cfg.logs_dir)
    verified_path = cfg.results_dir / f"run1_steering_verified_{variant}.json"
    if not verified_path.exists():
        raise FileNotFoundError(f"Missing verified steering file: {verified_path}")
    verified_data = json.loads(verified_path.read_text(encoding="utf-8"))
    v_lookup = {
        (int(r["layer"]), int(r["neuron"]), str(r["target_observable"])): r
        for r in verified_data.get("verified_neurons", [])
    }

    jobs = list_planned_sweep_jobs(include_extra_scenes=include_extra_scenes)
    needed_datasets = sorted({j["dataset"] for j in jobs})

    # Load one held-out developed midpoint test window per scene (strictly Test or OOD split!).
    scene_windows: Dict[str, TrajectoryWindow] = {}
    for ds_name in needed_datasets:
        if ds_name == "turbulent_radiative_layer_2D":
            ood_wins = load_ood_all_windows(
                cfg,
                ood_datasets=[ds_name],
                n_steps_output=max(rollout_steps, 10),
                max_windows_per_traj=1,
                normalization="zscore",
            )
            if ood_wins:
                scene_windows[ds_name] = ood_wins[0]
        else:
            sp = load_curated_splits(
                cfg,
                datasets=[ds_name],
                n_steps_output=max(rollout_steps, 10),
                max_windows_per_traj=1,
                normalization="zscore",
            )
            if sp["test"]:
                scene_windows[ds_name] = sp["test"][0]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    logger.info("Loading GPhyT-%s (%s) on %s for %d multi-alpha steering sweep jobs...", variant, dtype_name, device, len(jobs))
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)

    base_cache: Dict[str, np.ndarray] = {}
    lens_cache: Dict[int, np.ndarray] = {}
    manifest_entries: List[Dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        ds_name = str(job["dataset"])
        if ds_name not in scene_windows:
            logger.warning("Skipping %s: dataset window not found locally.", ds_name)
            continue
        layer = int(job["layer"])
        neuron = int(job["neuron"])
        obs = str(job["observable"])
        v_meta = v_lookup.get((layer, neuron, obs))
        if v_meta is None:
            logger.warning("Skipping L%d N%d (%s): not in verified results.", layer, neuron, obs)
            continue
        n_std = float(v_meta["neuron_std"])
        if layer not in lens_cache:
            lens_cache[layer] = compute_direct_field_lens(model, layer).numpy().astype(np.float32)

        pack_id = make_pack_id(layer, neuron, obs, ds_name)
        out_npz = cfg.results_dir / f"sweep_{pack_id}.npz"
        logger.info("[%d/%d] Running %d-alpha sweep for %s (std=%.4f)...", idx + 1, len(jobs), len(alphas), pack_id, n_std)
        res = collect_multi_alpha_steering_sweep(
            model=model,
            win=scene_windows[ds_name],
            layer=layer,
            neuron_idx=neuron,
            neuron_std=n_std,
            target_observable=obs,
            device=device,
            dtype=dtype,
            alphas=alphas,
            rollout_steps=rollout_steps,
            lens_stamp=lens_cache[layer][neuron],
            base_rollout_cache=base_cache.get(ds_name),
            out_npz_path=out_npz,
        )
        if ds_name not in base_cache:
            base_cache[ds_name] = res["base_frames"]

        m = res["meta"]
        st_m = res["arrays"]["steered_means"]
        b_m = res["arrays"]["base_means"]
        pos_max_idx = len(alphas) - 1
        neg_max_idx = 0
        logger.info(
            "  -> saved %s | t1 d(a=%.0f)=%+.5f d(a=%.0f)=%+.5f | max_abs_ratio=%.2fx (all_finite=%s)",
            out_npz.name,
            alphas[pos_max_idx],
            float(st_m[pos_max_idx, 0] - b_m[0]),
            alphas[neg_max_idx],
            float(st_m[neg_max_idx, 0] - b_m[0]),
            max(r for r in m["max_abs_ratio"] if np.isfinite(r)),
            all(m["is_finite"]),
        )
        manifest_entries.append(
            {
                "pack_id": pack_id,
                "npz_file": out_npz.name,
                "layer": layer,
                "neuron": neuron,
                "observable": obs,
                "dataset": ds_name,
                "alphas": m["alphas"],
                "rollout_steps": m["rollout_steps"],
                "all_finite": all(m["is_finite"]),
                "max_abs_ratio_by_alpha": m["max_abs_ratio"],
                "step1_shifts_by_alpha": [float(st_m[i, 0] - b_m[0]) for i in range(len(alphas))],
                "step5_shifts_by_alpha": [float(st_m[i, min(4, m["rollout_steps"] - 1)] - b_m[min(4, m["rollout_steps"] - 1)]) for i in range(len(alphas))],
            }
        )

    manifest = {
        "variant": variant,
        "dtype": dtype_name,
        "alphas": [float(a) for a in alphas],
        "rollout_steps": int(rollout_steps),
        "n_sweeps": len(manifest_entries),
        "sweeps": manifest_entries,
    }
    manifest_path = cfg.results_dir / "steering_interactive_manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
    tmp_m.replace(manifest_path)
    logger.info("Completed %d multi-alpha sweeps; manifest written to %s", len(manifest_entries), manifest_path)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest
