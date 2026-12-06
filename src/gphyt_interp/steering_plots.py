"""
Publication-grade, non-expert-readable steering visualizers (overlap cards, layman guide, sweep GIFs).

Global context:
    Replaces opaque side-by-side heatmaps with overlap-first, plain-English-annotated
    visualizations grounded 100% in raw `results/sweep_*.npz` (or fallback `rollout_*.npz`)
    and `results/run1_steering_verified_*.json`. Every figure preserves:
      - Exact natural 2:1 physical tank proportions with labeled walls,
      - True target observable fields (specifically exact frame-to-frame RMS motion
        for `temporal_rate` rather than static speed),
      - Matched symmetric color scales shared identically between Steered Delta and
        Norm-Matched Random Control Delta (zero graph crimes),
      - Explicit labeling distinguishing the audited +/-2 sigma operating point from
        stronger genuine GPhyT-XL visual demonstration settings.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from gphyt_interp.viz_metadata import (
    AUDITED_OPERATING_ALPHA,
    describe_neuron_polarity,
    extract_observable_2d_field,
    extract_structure_2d_field,
    get_featured_neuron_entry,
    get_observable_guide,
    get_scene_guide,
)


def _safe_savefig(path: Path, **kwargs: Any) -> None:
    """Save current matplotlib figure atomically (Windows Defender / viewer lock-safe)."""
    import os
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp" + path.suffix)
    plt.savefig(tmp, **kwargs)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.25 * (attempt + 1))


def _pick_demo_alpha_pair(
    alphas: Sequence[float],
    finites: Sequence[bool],
    max_ratios: Sequence[float],
) -> Tuple[int, int, float]:
    """Select the strongest physically clean positive/negative visual demo alpha indices."""
    a_list = [float(a) for a in alphas]
    candidates: List[Tuple[float, int, int]] = []
    for i_pos, a_val in enumerate(a_list):
        if a_val < 1.99 or not finites[i_pos] or max_ratios[i_pos] > 2.8:
            continue
        # Match opposing negative alpha.
        i_neg = int(np.argmin([abs(a + a_val) for a in a_list]))
        if abs(a_list[i_neg] + a_val) > 0.25 or not finites[i_neg] or max_ratios[i_neg] > 2.8:
            continue
        candidates.append((a_val, i_pos, i_neg))
    # Prefer 5 sigma or 8 sigma for clear visual deformation without saturation.
    preferred = [c for c in candidates if 4.5 <= c[0] <= 8.5]
    if preferred:
        best = preferred[-1]
        return best[1], best[2], best[0]
    if candidates:
        best = candidates[-1]
        return best[1], best[2], best[0]
    i_p = int(np.argmin([abs(a - AUDITED_OPERATING_ALPHA) for a in a_list]))
    i_n = int(np.argmin([abs(a + AUDITED_OPERATING_ALPHA) for a in a_list]))
    return i_p, i_n, abs(a_list[i_p])


def _best_slice_y_and_zoom_box(delta_yx: np.ndarray) -> Tuple[int, Tuple[int, int, int, int]]:
    """Choose an informative horizontal slice row `y_slice` and `80x40` spotlight box `(x0, x1, y0, y1)`."""
    ny, nx = delta_yx.shape
    # Avoid very edge rows so slice cuts cleanly through active interior plumes/vortices.
    margin_y = max(4, ny // 8)
    row_energy = np.mean(np.abs(delta_yx[margin_y : ny - margin_y, :]), axis=1)
    y_slice = int(margin_y + int(np.argmax(row_energy)))

    # Smooth |delta| with a coarse box filter to locate the most vivid plume/vortex region.
    box_w = min(80, nx // 2)
    box_h = min(40, ny // 2)
    abs_d = np.abs(delta_yx)
    best_score = -1.0
    best_box = (nx // 4, nx // 4 + box_w, ny // 4, ny // 4 + box_h)
    step_x = max(8, box_w // 4)
    step_y = max(4, box_h // 4)
    for y0 in range(4, max(5, ny - box_h - 4), step_y):
        for x0 in range(8, max(9, nx - box_w - 8), step_x):
            sc = float(abs_d[y0 : y0 + box_h, x0 : x0 + box_w].mean())
            if sc > best_score:
                best_score = sc
                best_box = (x0, x0 + box_w, y0, y0 + box_h)
    return y_slice, best_box


def _smooth_2d_for_contour(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """Gentle 3x3 box smoothing used strictly for clean plume-edge contour display (never modifies numeric data)."""
    out = np.asarray(arr, dtype=np.float32)
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    return out


def _draw_overlap_annotations(
    ax: plt.Axes,
    base_yx: np.ndarray,
    steered_yx: np.ndarray,
    obs: str,
    du_yx: Optional[np.ndarray] = None,
    struct_prev_yx: Optional[np.ndarray] = None,
    struct_base_yx: Optional[np.ndarray] = None,
    struct_steered_yx: Optional[np.ndarray] = None,
    xlim: Optional[Tuple[int, int]] = None,
    ylim: Optional[Tuple[int, int]] = None,
    sparse_step: Tuple[int, int] = (14, 16),
) -> None:
    """Overlay unsteered vs steered contours, differential push arrows, or plume motion trails."""
    ny, nx = base_yx.shape
    xs = np.arange(nx)
    ys = np.arange(ny)
    guide = get_observable_guide(obs)

    if obs == "temporal_rate" and struct_base_yx is not None and struct_steered_yx is not None:
        # Plume-front motion trail: lightly smoothed edge so previous (cyan), unsteered (white dashed), and steered (lime) are crisp!
        sb_sm = _smooth_2d_for_contour(struct_base_yx, passes=3)
        ss_sm = _smooth_2d_for_contour(struct_steered_yx, passes=3)
        lvl = float(np.percentile(sb_sm, 65))
        lw_scale = 1.35 if xlim is not None else 0.95
        if struct_prev_yx is not None:
            sp_sm = _smooth_2d_for_contour(struct_prev_yx, passes=3)
            ax.contour(xs, ys, sp_sm, levels=[lvl], colors=["#38bdf8"], linewidths=[lw_scale * 0.9], linestyles=":", alpha=0.88)
        ax.contour(xs, ys, sb_sm, levels=[lvl], colors=["#ffffff"], linewidths=[lw_scale * 1.15], linestyles="--", alpha=0.92)
        ax.contour(xs, ys, ss_sm, levels=[lvl], colors=["#a3e635"], linewidths=[lw_scale * 1.25], linestyles="-", alpha=0.95)
    else:
        # Structural anchor: unsteered (dashed black/white) vs steered (solid gold/lime) iso-contours.
        if guide["signed"]:
            q_hi = float(np.percentile(np.abs(base_yx), 72))
            levels = [-q_hi, q_hi] if q_hi > 1e-4 else [0.0]
        else:
            levels = [float(np.percentile(base_yx, 70))]
        try:
            ax.contour(xs, ys, base_yx, levels=levels, colors=["#0f172a"], linewidths=[1.25], linestyles="--", alpha=0.82)
            ax.contour(xs, ys, steered_yx, levels=levels, colors=["#facc15"], linewidths=[1.35], linestyles="-", alpha=0.92)
        except ValueError:
            pass

    # Subsampled differential velocity push arrows (sqrt-scaled for visual clarity without hairball clutter).
    if du_yx is not None and obs in ("vel_x", "vel_y", "vorticity", "kinetic_energy", "enstrophy"):
        sy, sx = sparse_step
        y_lo, y_hi = ylim if ylim is not None else (0, ny)
        x_lo, x_hi = xlim if xlim is not None else (0, nx)
        gy = np.arange(y_lo + sy // 2, y_hi, sy)
        gx = np.arange(x_lo + sx // 2, x_hi, sx)
        if len(gx) > 0 and len(gy) > 0:
            sub_u = du_yx[np.ix_(gy, gx, [0])][..., 0]
            sub_v = du_yx[np.ix_(gy, gx, [1])][..., 0]
            mag = np.sqrt(sub_u**2 + sub_v**2) + 1e-8
            scale_ref = max(float(np.percentile(mag, 95)), 1e-6)
            # Sqrt-compressed length preserves directional clarity across both strong & gentle regions.
            norm_len = np.sqrt(np.clip(mag / scale_ref, 0.0, 1.5))
            u_vis = (sub_u / mag) * norm_len
            v_vis = (sub_v / mag) * norm_len
            ax.quiver(
                gx,
                gy,
                u_vis,
                v_vis,
                color="#111827",
                edgecolor="#ffffff",
                linewidth=0.35,
                scale=22 if xlim is None else 11,
                width=0.0055 if xlim is None else 0.009,
                headwidth=3.6,
                headlength=4.0,
                alpha=0.88,
            )


def _load_rollout_or_sweep(path: Path) -> Dict[str, Any]:
    """Load either a new multi-alpha `sweep_*.npz` or a legacy `rollout_*.npz` into a unified dict."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    is_sweep = "steered_obs" in data.files

    if is_sweep:
        alphas = [float(a) for a in meta["alphas"]]
        zero_idx = int(meta["zero_alpha_idx"])
        finites = meta.get("is_finite", [True] * len(alphas))
        max_ratios = meta.get("max_abs_ratio", [1.0] * len(alphas))
        pos_demo_idx, neg_demo_idx, demo_alpha = _pick_demo_alpha_pair(alphas, finites, max_ratios)
        pos2_idx = int(np.argmin([abs(a - AUDITED_OPERATING_ALPHA) for a in alphas]))
        neg2_idx = int(np.argmin([abs(a + AUDITED_OPERATING_ALPHA) for a in alphas]))
        return {
            "is_sweep": True,
            "meta": meta,
            "layer": int(meta["layer"]),
            "neuron": int(meta["neuron"]),
            "observable": str(meta["observable"]),
            "dataset": str(meta["dataset"]),
            "alphas": alphas,
            "zero_idx": zero_idx,
            "pos_demo_idx": pos_demo_idx,
            "neg_demo_idx": neg_demo_idx,
            "demo_alpha": demo_alpha,
            "pos2_idx": pos2_idx,
            "neg2_idx": neg2_idx,
            "base_obs": np.asarray(data["base_obs"], dtype=np.float32),
            "steered_obs": np.asarray(data["steered_obs"], dtype=np.float32),
            "ctrl_obs": np.asarray(data["ctrl_obs"], dtype=np.float32),
            "local_obs": np.asarray(data["local_obs"], dtype=np.float32),
            "steered_vel": np.asarray(data["steered_vel"], dtype=np.float32),
            "base_struct": np.asarray(data["base_struct"], dtype=np.float32),
            "init_struct": np.asarray(data["init_struct"], dtype=np.float32),
            "steered_struct": np.asarray(data["steered_struct"], dtype=np.float32) if "steered_struct" in data.files else None,
            "steered_means": np.asarray(data["steered_means"], dtype=np.float32),
            "ctrl_means": np.asarray(data["ctrl_means"], dtype=np.float32),
            "base_means": np.asarray(data["base_means"], dtype=np.float32),
            "patch_box": meta.get("patch_box"),
            "direct_field_lens": np.asarray(data["direct_field_lens"], dtype=np.float32),
        }

    # Legacy `rollout_*.npz` (alphas = [-2, 0, +2]).
    obs = str(meta["observable"])
    ds = str(meta["dataset"])
    last_inp = np.asarray(data["input_prompt"][-1], dtype=np.float32)
    base_f = np.asarray(data["base"], dtype=np.float32)
    pos_f = np.asarray(data["steered_pos"], dtype=np.float32)
    neg_f = np.asarray(data["steered_neg"], dtype=np.float32)
    ctrl_f = np.asarray(data["random_control"], dtype=np.float32)
    loc_f = np.asarray(data["steered_local"], dtype=np.float32)

    base_obs = extract_observable_2d_field(base_f, obs, prev_frame=last_inp)
    pos_obs = extract_observable_2d_field(pos_f, obs, prev_frame=last_inp)
    neg_obs = extract_observable_2d_field(neg_f, obs, prev_frame=last_inp)
    ctrl_obs_p = extract_observable_2d_field(ctrl_f, obs, prev_frame=last_inp)
    loc_obs_p = extract_observable_2d_field(loc_f[:2], obs, prev_frame=last_inp)

    steered_obs = np.stack([neg_obs, base_obs, pos_obs], axis=0)
    ctrl_obs = np.stack([base_obs - (ctrl_obs_p - base_obs), base_obs, ctrl_obs_p], axis=0)
    local_obs = np.stack([base_obs[:2], base_obs[:2], loc_obs_p], axis=0)
    steered_vel = np.stack([neg_f[..., 3:5], base_f[..., 3:5], pos_f[..., 3:5]], axis=0)
    base_struct = extract_structure_2d_field(base_f, ds)
    init_struct = extract_structure_2d_field(last_inp, ds)
    steered_struct = np.stack(
        [extract_structure_2d_field(neg_f, ds), base_struct, extract_structure_2d_field(pos_f, ds)], axis=0
    )

    return {
        "is_sweep": False,
        "meta": meta,
        "layer": int(meta["layer"]),
        "neuron": int(meta["neuron"]),
        "observable": obs,
        "dataset": ds,
        "alphas": [-2.0, 0.0, 2.0],
        "zero_idx": 1,
        "pos_demo_idx": 2,
        "neg_demo_idx": 0,
        "demo_alpha": 2.0,
        "pos2_idx": 2,
        "neg2_idx": 0,
        "base_obs": base_obs,
        "steered_obs": steered_obs,
        "ctrl_obs": ctrl_obs,
        "local_obs": local_obs,
        "steered_vel": steered_vel,
        "base_struct": base_struct,
        "init_struct": init_struct,
        "steered_struct": steered_struct if obs == "temporal_rate" else None,
        "steered_means": steered_obs.mean(axis=(2, 3)),
        "ctrl_means": ctrl_obs.mean(axis=(2, 3)),
        "base_means": base_obs.mean(axis=(1, 2)),
        "patch_box": None,
        "direct_field_lens": np.asarray(data["direct_field_lens"], dtype=np.float32),
    }


def plot_readable_steering_card(
    npz_path: Path,
    neuron_meta: Dict[str, Any],
    out_png: Path,
    out_gif: Path,
    main_variant: str,
) -> Dict[str, Any]:
    """Render an intuitive, overlap-first 8-panel steering card PNG and animated dial-sweep GIF."""
    pack = _load_rollout_or_sweep(npz_path)
    layer = pack["layer"]
    neuron = pack["neuron"]
    obs = pack["observable"]
    dataset = pack["dataset"]
    alphas = pack["alphas"]
    zero_idx = pack["zero_idx"]
    pos_idx = pack["pos_demo_idx"]
    neg_idx = pack["neg_demo_idx"]
    demo_alpha = pack["demo_alpha"]
    pos2_idx = pack["pos2_idx"]
    neg2_idx = pack["neg2_idx"]

    guide = get_observable_guide(obs)
    scene = get_scene_guide(dataset)
    featured = get_featured_neuron_entry(layer, neuron, obs)
    nickname = featured["nickname"] if featured else f"L{layer} N{neuron} ({guide['layman_name']})"

    base_obs = pack["base_obs"]  # (T, X, Y)
    t_steps = int(base_obs.shape[0])
    t_show = min(4, t_steps - 1)

    # Transpose `(X, Y) -> (Y, X)` so horizontal is tank width X (256) and vertical is height Y (128).
    base_yx = base_obs[t_show].T
    pos_yx = pack["steered_obs"][pos_idx, t_show].T
    neg_yx = pack["steered_obs"][neg_idx, t_show].T
    ctrl_yx = pack["ctrl_obs"][pos_idx, t_show].T
    delta_pos_yx = pos_yx - base_yx
    delta_ctrl_yx = ctrl_yx - base_yx

    # Differential velocity quiver array `(Y, X, 2)`.
    du_yx = np.swapaxes(pack["steered_vel"][pos_idx, t_show] - pack["steered_vel"][zero_idx, t_show], 0, 1)

    # Optional structure contours for `temporal_rate` plume motion trails.
    st_prev = (pack["base_struct"][t_show - 1].T if t_show > 0 else pack["init_struct"].T) if obs == "temporal_rate" else None
    st_base = pack["base_struct"][t_show].T if obs == "temporal_rate" else None
    st_pos = pack["steered_struct"][pos_idx, t_show].T if (obs == "temporal_rate" and pack["steered_struct"] is not None) else None

    # Field color limits anchored on unsteered base + audited +/-2 sigma.
    pool = np.concatenate([base_yx.ravel(), pack["steered_obs"][pos2_idx, t_show].ravel(), pack["steered_obs"][neg2_idx, t_show].ravel()])
    vmin, vmax = float(np.percentile(pool, 2)), float(np.percentile(pool, 98))
    if guide["signed"]:
        vlim = max(abs(vmin), abs(vmax), 1e-4)
        vmin, vmax = -vlim, vlim
    else:
        vmin = max(0.0, vmin)
        vmax = max(vmax, vmin + 1e-4)

    # Exact shared symmetric difference scale for Steered Delta AND Random Control Delta (zero graph crime!).
    dlim = max(
        float(np.percentile(np.abs(delta_pos_yx), 99.2)),
        float(np.percentile(np.abs(delta_ctrl_yx), 99.2)),
        1e-5,
    )

    slope_sign = float(pack["steered_means"][pos2_idx, 0] - pack["base_means"][0])
    if neuron_meta and abs(neuron_meta.get("operating_target_shift", 0.0)) > 0:
        slope_sign = float(neuron_meta["operating_target_shift"])
    polarity = describe_neuron_polarity(obs, slope_sign)
    y_slice, (zx0, zx1, zy0, zy1) = _best_slice_y_and_zoom_box(delta_pos_yx)
    alpha_tag = f"+{demo_alpha:g}σ Demo" if abs(demo_alpha - 2.0) > 0.1 else "+2σ Audited"

    fig = plt.figure(figsize=(20.0, 9.8), facecolor="#ffffff", layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.22)

    # ---- ROW 0: 2D Spatial Views (Natural 2:1 Tank Aspect Ratio!) ----
    # Panel (0, 0): Steered (+alpha) Overlapped with Unsteered Contours & Push Arrows
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(pos_yx, origin="lower", aspect="equal", cmap=guide["colormap"], vmin=vmin, vmax=vmax)
    _draw_overlap_annotations(
        ax0, base_yx, pos_yx, obs, du_yx=du_yx, struct_prev_yx=st_prev, struct_base_yx=st_base, struct_steered_yx=st_pos
    )
    ax0.axhline(y_slice, color="#22d3ee", ls="--", lw=1.4, alpha=0.95)
    ax0.text(6, min(base_yx.shape[0] - 10, y_slice + 4), "1D slice", color="#0f172a", fontsize=7.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="#ecfeff", ec="#06b6d4", alpha=0.9))
    rect = mpatches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, lw=1.5, ec="#ffffff", fc="none", ls="-")
    ax0.add_patch(rect)
    p1_sub = (
        "Cyan=t−1 · White dashed=Base · Lime=Steered"
        if obs == "temporal_rate"
        else "Dashed=Base · Gold=Steered · Arrows=Δ push"
    )
    ax0.set_title(f"1. Steered ({alpha_tag}) + Base Overlap\n{p1_sub}", fontsize=8.8, fontweight="bold")
    ax0.set_xlabel(scene["bottom_note"], fontsize=7.8, color="#334155")
    ax0.set_ylabel(scene["y_label"], fontsize=7.8, color="#334155")
    ax0.set_xticks([])
    ax0.set_yticks([])
    plt.colorbar(im0, ax=ax0, fraction=0.032, pad=0.03)

    # Panel (0, 1): Zoomed Spotlight Box (Magnified Readout)
    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(pos_yx, origin="lower", aspect="equal", cmap=guide["colormap"], vmin=vmin, vmax=vmax)
    _draw_overlap_annotations(
        ax1,
        base_yx,
        pos_yx,
        obs,
        du_yx=du_yx,
        struct_prev_yx=st_prev,
        struct_base_yx=st_base,
        struct_steered_yx=st_pos,
        xlim=(zx0, zx1),
        ylim=(zy0, zy1),
        sparse_step=(6, 7),
    )
    ax1.set_xlim(zx0, zx1)
    ax1.set_ylim(zy0, zy1)
    # Mark peak-delta point inside zoom box with explicit human-readable readout!
    sub_d = np.abs(delta_pos_yx[zy0:zy1, zx0:zx1])
    py_rel, px_rel = np.unravel_index(int(np.argmax(sub_d)), sub_d.shape)
    px_abs, py_abs = zx0 + int(px_rel), zy0 + int(py_rel)
    b_pt, s_pt = float(base_yx[py_abs, px_abs]), float(pos_yx[py_abs, px_abs])
    ax1.plot(px_abs, py_abs, "o", ms=7, mfc="#facc15", mec="#0f172a", mew=1.4)
    ax1.text(
        zx0 + 2,
        zy0 + 2.5,
        f"Spot Readout: Base {b_pt:+.3f} → Steered {s_pt:+.3f} (Δ={s_pt-b_pt:+.3f})",
        fontsize=7.6,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef9c3", ec="#ca8a04", alpha=0.94),
    )
    ax1.set_title("2. Zoomed Spotlight (White Box)\nSee exact contour shift & spot reading", fontsize=9.2, fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])
    plt.colorbar(im1, ax=ax1, fraction=0.032, pad=0.03)

    # Panel (0, 2): Target Neuron Delta Map (Steered - Base)
    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(delta_pos_yx, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
    mean_dp = float(delta_pos_yx.mean())
    ax2.text(
        6,
        6,
        f"Tank Mean Δ = {mean_dp:+.4g}",
        fontsize=8.0,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#0284c7", alpha=0.92),
    )
    ax2.set_title(f"3. Target Change Δ (Steered {alpha_tag} − Base)\nRed = Increased, Blue = Decreased", fontsize=9.2, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])
    plt.colorbar(im2, ax=ax2, fraction=0.032, pad=0.03)

    # Panel (0, 3): Norm-Matched Random Control Delta Map (EXACT SAME COLOR SCALE!)
    ax3 = fig.add_subplot(gs[0, 3])
    im3 = ax3.imshow(delta_ctrl_yx, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
    mean_dc = float(delta_ctrl_yx.mean())
    ax3.text(
        6,
        6,
        f"Random Ctrl Mean Δ = {mean_dc:+.4g}",
        fontsize=8.0,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#9333ea", alpha=0.92),
    )
    ax3.set_title("4. Norm-Matched Random Neuron Δ (SAME Scale)\nEqually strong random unit → balanced noise", fontsize=9.2, fontweight="bold")
    ax3.set_xticks([])
    ax3.set_yticks([])
    plt.colorbar(im3, ax=ax3, fraction=0.032, pad=0.03)

    # ---- ROW 1: Quantitative Proof Panels (Knob alpha <-> Quantity Change) ----
    # Panel (1, 0): Overlapped 1D Cross-Section Slice along `y_slice`
    ax4 = fig.add_subplot(gs[1, 0])
    x_coord = np.arange(base_yx.shape[1])
    b_line = base_yx[y_slice]
    p_line = pos_yx[y_slice]
    n_line = neg_yx[y_slice]
    c_line = ctrl_yx[y_slice]
    ax4.fill_between(x_coord, b_line, p_line, color="#ef4444", alpha=0.20)
    ax4.fill_between(x_coord, b_line, n_line, color="#2563eb", alpha=0.20)
    ax4.plot(x_coord, b_line, "--", color="#1e293b", lw=1.6, label="Unsteered (α=0)")
    ax4.plot(x_coord, p_line, "-", color="#dc2626", lw=1.8, label=f"Steered (+{demo_alpha:g}σ)")
    ax4.plot(x_coord, n_line, "-", color="#2563eb", lw=1.8, label=f"Steered (−{demo_alpha:g}σ)")
    ax4.plot(x_coord, c_line, ":", color="#9333ea", lw=1.3, alpha=0.85, label="Random Ctrl")
    ax4.set_title(f"5. Overlapped 1D Tank Slice (Row y={y_slice})\nShaded area = exact Δ from steering", fontsize=9.2, fontweight="bold")
    ax4.set_xlabel("Tank Width (x pixel)", fontsize=8.2)
    ax4.set_ylabel(guide["layman_name"], fontsize=8.2)
    ax4.legend(fontsize=7.0, loc="best", ncol=2)
    ax4.grid(True, alpha=0.25)

    # Panel (1, 1): Tank-Wide Mean Over Rollout Time t=1..T
    ax5 = fig.add_subplot(gs[1, 1])
    ts = np.arange(1, t_steps + 1)
    bm = pack["base_means"]
    pm = pack["steered_means"][pos_idx]
    nm = pack["steered_means"][neg_idx]
    cm = pack["ctrl_means"][pos_idx]
    ax5.fill_between(ts, bm, pm, color="#ef4444", alpha=0.16)
    ax5.fill_between(ts, bm, nm, color="#2563eb", alpha=0.16)
    ax5.plot(ts, bm, "--", color="#1e293b", lw=1.8, label="Unsteered (α=0)")
    ax5.plot(ts, pm, "o-", color="#dc2626", lw=2.0, ms=4, label=f"Steered (+{demo_alpha:g}σ)")
    ax5.plot(ts, nm, "s-", color="#2563eb", lw=2.0, ms=4, label=f"Steered (−{demo_alpha:g}σ)")
    if abs(demo_alpha - 2.0) > 0.1:
        ax5.plot(ts, pack["steered_means"][pos2_idx], "-", color="#f97316", lw=1.2, alpha=0.85, label="Audited (+2σ)")
        ax5.plot(ts, pack["steered_means"][neg2_idx], "-", color="#38bdf8", lw=1.2, alpha=0.85, label="Audited (−2σ)")
    ax5.plot(ts, cm, ":", color="#9333ea", lw=1.6, label=f"Random Ctrl (+{demo_alpha:g}σ)")
    ax5.axvline(t_show + 1, ls=":", color="#64748b", lw=1.1)
    ax5.set_title(f"6. Tank Average Over Time (t=1..{t_steps})\nSteering accumulates cleanly vs Random Ctrl", fontsize=9.2, fontweight="bold")
    ax5.set_xlabel("Autoregressive Step t", fontsize=8.2)
    ax5.set_ylabel(f"Tank Mean {guide['symbol']}", fontsize=8.2)
    ax5.legend(fontsize=6.6, loc="best", ncol=2)
    ax5.grid(True, alpha=0.25)

    # Panel (1, 2): Dose-Response Curve (Knob alpha -> Delta Quantity vs M=100 Control Band)
    ax6 = fig.add_subplot(gs[1, 2])
    m_ctrl = int(neuron_meta.get("vs_random_neurons", {}).get("m", 30))
    dc = neuron_meta.get("dose_curve", [])
    c_p95 = float(neuron_meta.get("vs_random_neurons", {}).get("control_p95", 0.0))
    if dc:
        a_aud = [d["alpha"] for d in dc]
        m_aud = [d["target_shift_ci"]["mean"] for d in dc]
        lo_ci = [d["target_shift_ci"]["ci_low"] for d in dc]
        hi_ci = [d["target_shift_ci"]["ci_high"] for d in dc]
        ax6.fill_between(a_aud, lo_ci, hi_ci, color="#0284c7", alpha=0.22, label="Audited 95% Traj CI")
        ax6.plot(a_aud, m_aud, "o-", color="#0284c7", lw=2.3, ms=5, label="Audited 2-Domain Test")
    if pack["is_sweep"]:
        # Overlay genuine 1-step sweep shifts on this scene across extended alpha ladder!
        sw_deltas = (pack["steered_means"][:, 0] - pack["base_means"][0]).tolist()
        sw_ctrl = (pack["ctrl_means"][:, 0] - pack["base_means"][0]).tolist()
        ax6.plot(alphas, sw_deltas, "d--", color="#ea580c", lw=1.4, ms=4, alpha=0.85, label=f"This Scene ({min(alphas):g}..+{max(alphas):g}σ)")
        ax6.plot(alphas, sw_ctrl, ":", color="#9333ea", lw=1.3, alpha=0.8, label="Random Ctrl Sweep")
    if c_p95 > 0:
        ax6.axhspan(-c_p95, c_p95, color="#e11d48", alpha=0.14, label=f"M={m_ctrl} Rand Ctrl p95")
    ax6.axhline(0.0, ls=":", color="#475569", lw=1)
    ax6.axvline(0.0, ls=":", color="#475569", lw=1)
    rho = float(neuron_meta.get("monotonicity_spearman_rho", 0.0))
    z_rn = float(neuron_meta.get("vs_random_neurons", {}).get("z_score", 0.0))
    p_perm = float(neuron_meta.get("vs_random_neurons", {}).get("p_value", 1.0))
    ax6.set_title(f"7. Knob α → Change in {guide['symbol']}\nρ={rho:+.2f}, z={z_rn:+.1f}, p_perm={p_perm:.3f} (M={m_ctrl})", fontsize=9.2, fontweight="bold")
    ax6.set_xlabel("Steering Scalar α (σ units)", fontsize=8.2)
    ax6.set_ylabel(f"1-Step Δ {guide['symbol']}", fontsize=8.2)
    ax6.legend(fontsize=6.6, loc="best")
    ax6.grid(True, alpha=0.25)

    # Panel (1, 3): Localized 2x2 Center Patch Steering Δ (t=1) with Dashed Target & Halo Box
    ax7 = fig.add_subplot(gs[1, 3])
    loc_yx = pack["local_obs"][pos_idx, 0].T - base_obs[0].T
    dloc_lim = max(float(np.percentile(np.abs(loc_yx), 99.6)), 1e-5)
    im7 = ax7.imshow(loc_yx, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-dloc_lim, vmax=dloc_lim)
    pb = pack.get("patch_box")
    if pb:
        # Note: patch_box x0..x1 is along X (horizontal), y0..y1 along Y (vertical)!
        ax7.add_patch(
            mpatches.Rectangle(
                (pb["x0"], pb["y0"]), pb["x1"] - pb["x0"], pb["y1"] - pb["y0"],
                lw=1.4, ec="#0f172a", fc="none", ls="--",
            )
        )
        ax7.add_patch(
            mpatches.Rectangle(
                (pb["halo_x0"], pb["halo_y0"]), pb["halo_x1"] - pb["halo_x0"], pb["halo_y1"] - pb["halo_y0"],
                lw=1.1, ec="#475569", fc="none", ls=":",
            )
        )
    loc_pct = float(neuron_meta.get("localized_patch_energy_frac", 0.0)) * 100.0
    loc_s3 = float(neuron_meta.get("localized_step3_energy_frac", 0.0)) * 100.0
    ood_z = ((neuron_meta.get("ood_transfer") or {}).get("vs_random_neurons") or {}).get("z_score")
    ood_str = f" | OOD z={ood_z:+.1f}" if ood_z is not None and np.isfinite(ood_z) else ""
    ax7.set_title(
        f"8. Localized 2×2 Center-Patch Steering (t=1)\n{loc_pct:.1f}% in halo (Step-3: {loc_s3:.1f}%){ood_str}",
        fontsize=9.2,
        fontweight="bold",
    )
    ax7.set_xticks([])
    ax7.set_yticks([])
    plt.colorbar(im7, ax=ax7, fraction=0.032, pad=0.03)

    fig.suptitle(
        f"GPhyT-{main_variant} · Layer {layer}, Neuron {neuron}: {nickname} ({scene['layman_name']}, t={t_show+1})\n"
        f"HOW TO READ:  {guide['pos_label']}   |   {guide['neg_label']}   •   {polarity['alpha_pos_text']}",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )
    _safe_savefig(out_png, dpi=165, bbox_inches="tight")
    plt.close(fig)

    # ---- Build Upgraded Animated Steering Sweep GIF (Dial-Sweep if sweep_*, else Rollout Overlap!) ----
    gif_frames: List[np.ndarray] = []
    if pack["is_sweep"]:
        # Sweep back and forth smoothly across genuine GPhyT-XL alpha values up to demo_alpha!
        valid_idxs = [i for i, a in enumerate(alphas) if abs(a) <= demo_alpha + 0.05]
        # Start at 0 -> +max -> 0 -> -max -> 0 so viewers immediately see unsteered vs steered!
        pos_side = [i for i in valid_idxs if alphas[i] >= 0]
        neg_side = [i for i in valid_idxs if alphas[i] <= 0][::-1]
        seq_idxs = pos_side + pos_side[-2::-1] + neg_side[1:] + neg_side[-2::-1]
        for ai in seq_idxs:
            a_val = alphas[ai]
            s_yx = pack["steered_obs"][ai, t_show].T
            c_yx = pack["ctrl_obs"][ai, t_show].T
            d_yx = s_yx - base_yx
            dc_yx = c_yx - base_yx
            du_f = np.swapaxes(pack["steered_vel"][ai, t_show] - pack["steered_vel"][zero_idx, t_show], 0, 1)
            st_cur = pack["steered_struct"][ai, t_show].T if (obs == "temporal_rate" and pack["steered_struct"] is not None) else None

            fig_g = plt.figure(figsize=(13.6, 3.9), facecolor="#0f172a", layout="constrained")
            gs_g = fig_g.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.15], wspace=0.14)

            # Panel 1: Steered + Unsteered Overlap
            ax_a = fig_g.add_subplot(gs_g[0, 0])
            ax_a.imshow(s_yx, origin="lower", aspect="equal", cmap=guide["colormap"], vmin=vmin, vmax=vmax)
            _draw_overlap_annotations(
                ax_a, base_yx, s_yx, obs, du_yx=du_f if abs(a_val) > 0.1 else None,
                struct_prev_yx=st_prev, struct_base_yx=st_base, struct_steered_yx=st_cur,
                sparse_step=(16, 18),
            )
            ax_a.axhline(y_slice, color="#22d3ee", ls="--", lw=1.2, alpha=0.9)
            a_badge = "UNSTEERED (α = 0)" if abs(a_val) < 0.05 else f"STEERED α = {a_val:+.0f}σ"
            ax_a.set_title(f"{a_badge}  (Dashed = Base)", color="#f8fafc", fontsize=9.8, fontweight="bold")
            ax_a.set_xticks([])
            ax_a.set_yticks([])

            # Panel 2: Difference Δ (Steered - Base) at fixed scale across sweep!
            ax_b = fig_g.add_subplot(gs_g[0, 1])
            ax_b.imshow(d_yx, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
            ax_b.set_title(
                f"Δ (Steered − Base) | Mean Δ = {d_yx.mean():+.4g}\nvs Random Ctrl Mean Δ = {dc_yx.mean():+.4g}",
                color="#f8fafc",
                fontsize=9.2,
                fontweight="bold",
            )
            ax_b.set_xticks([])
            ax_b.set_yticks([])

            # Panel 3: Live Overlapped 1D Cross-Section Slice
            ax_c = fig_g.add_subplot(gs_g[0, 2], facecolor="#111827")
            col_c = "#f97316" if a_val > 0 else ("#38bdf8" if a_val < 0 else "#94a3b8")
            ax_c.fill_between(x_coord, b_line, s_yx[y_slice], color=col_c, alpha=0.30)
            ax_c.plot(x_coord, b_line, "--", color="#e2e8f0", lw=1.4, label="Base (α=0)")
            ax_c.plot(x_coord, s_yx[y_slice], "-", color=col_c, lw=2.0, label=f"Steered ({a_val:+.0f}σ)")
            ax_c.plot(x_coord, c_yx[y_slice], ":", color="#c084fc", lw=1.2, label="Random Ctrl")
            y_lo_1d = min(b_line.min(), pos_yx[y_slice].min(), neg_yx[y_slice].min())
            y_hi_1d = max(b_line.max(), pos_yx[y_slice].max(), neg_yx[y_slice].max())
            pad_1d = max((y_hi_1d - y_lo_1d) * 0.12, 1e-4)
            ax_c.set_ylim(y_lo_1d - pad_1d, y_hi_1d + pad_1d)
            ax_c.set_title(f"Live 1D Tank Slice (Row y={y_slice})", color="#f8fafc", fontsize=9.5, fontweight="bold")
            ax_c.set_xlabel("Tank Width x", color="#cbd5e1", fontsize=8)
            ax_c.set_ylabel(guide["symbol"], color="#cbd5e1", fontsize=8)
            ax_c.tick_params(colors="#cbd5e1", labelsize=7.5)
            for sp_k in ax_c.spines.values():
                sp_k.set_color("#334155")
            ax_c.grid(True, color="#1e293b", alpha=0.7)
            ax_c.legend(fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", loc="upper right")

            fig_g.suptitle(
                f"L{layer} N{neuron} ({nickname}) — Genuine GPhyT-{main_variant} Interactive Dial Sweep  |  {guide['pos_label']}",
                color="#38bdf8",
                fontsize=10.2,
                fontweight="bold",
            )
            fig_g.canvas.draw()
            rgba = np.asarray(fig_g.canvas.buffer_rgba())
            gif_frames.append(rgba[..., :3].copy())
            plt.close(fig_g)
        frame_dur = 0.42
    else:
        # Legacy rollout GIF with overlapped 1D slice & Δ map!
        n_steps = min(t_steps, 10)
        for ti in range(n_steps):
            bf = base_obs[ti].T
            pf = pack["steered_obs"][pos_idx, ti].T
            cf = pack["ctrl_obs"][pos_idx, ti].T
            df = pf - bf
            fig_g = plt.figure(figsize=(12.8, 3.6), facecolor="#0f172a", layout="constrained")
            gs_g = fig_g.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.1], wspace=0.14)
            ax_a = fig_g.add_subplot(gs_g[0, 0])
            ax_a.imshow(pf, origin="lower", aspect="equal", cmap=guide["colormap"], vmin=vmin, vmax=vmax)
            ax_a.axhline(y_slice, color="#22d3ee", ls="--", lw=1.1)
            ax_a.set_title(f"Steered +{demo_alpha:g}σ (t={ti+1})", color="#f8fafc", fontsize=9.5, fontweight="bold")
            ax_a.set_xticks([])
            ax_a.set_yticks([])

            ax_b = fig_g.add_subplot(gs_g[0, 1])
            ax_b.imshow(df, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
            ax_b.set_title(f"Δ (Steered − Base) | Mean={df.mean():+.4g}", color="#f8fafc", fontsize=9.2, fontweight="bold")
            ax_b.set_xticks([])
            ax_b.set_yticks([])

            ax_c = fig_g.add_subplot(gs_g[0, 2], facecolor="#111827")
            ax_c.fill_between(x_coord, bf[y_slice], pf[y_slice], color="#f97316", alpha=0.30)
            ax_c.plot(x_coord, bf[y_slice], "--", color="#e2e8f0", lw=1.4, label="Base")
            ax_c.plot(x_coord, pf[y_slice], "-", color="#f97316", lw=1.8, label=f"+{demo_alpha:g}σ")
            ax_c.plot(x_coord, cf[y_slice], ":", color="#c084fc", lw=1.2, label="Ctrl")
            ax_c.set_title(f"1D Tank Slice (t={ti+1})", color="#f8fafc", fontsize=9.5, fontweight="bold")
            ax_c.tick_params(colors="#cbd5e1", labelsize=7.5)
            ax_c.legend(fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", loc="upper right")
            fig_g.canvas.draw()
            rgba = np.asarray(fig_g.canvas.buffer_rgba())
            gif_frames.append(rgba[..., :3].copy())
            plt.close(fig_g)
        frame_dur = 0.45

    if gif_frames:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        tmp_gif = out_gif.with_name(out_gif.stem + "_tmp.gif")
        imageio.mimsave(tmp_gif, gif_frames, duration=frame_dur, loop=0)
        import os
        os.replace(tmp_gif, out_gif)

    return {
        "layer": layer,
        "neuron": neuron,
        "observable": obs,
        "dataset": dataset,
        "nickname": nickname,
        "demo_alpha": float(demo_alpha),
        "png": out_png.name,
        "gif": out_gif.name,
    }


def plot_layman_steering_guide(
    flagship_paths: Sequence[Tuple[Path, Dict[str, Any]]],
    out_png: Path,
    main_variant: str = "XL",
) -> Optional[Path]:
    """Render a 4-row flagship 'How to Read Steered Physics Neurons' visual primer for non-physicists."""
    items = [(p, m) for p, m in flagship_paths if p.exists()]
    if not items:
        return None

    n_rows = len(items)
    fig = plt.figure(figsize=(20.0, 3.65 * n_rows + 1.25), facecolor="#ffffff", layout="constrained")
    gs = fig.add_gridspec(n_rows, 4, width_ratios=[1.15, 1.35, 1.15, 1.05], wspace=0.14, hspace=0.26)

    accent_colors = ["#0284c7", "#7c3aed", "#059669", "#ea580c"]

    for r_idx, (npz_p, n_meta) in enumerate(items):
        pack = _load_rollout_or_sweep(npz_p)
        layer, neuron, obs = pack["layer"], pack["neuron"], pack["observable"]
        guide = get_observable_guide(obs)
        featured = get_featured_neuron_entry(layer, neuron, obs)
        nickname = featured["nickname"] if featured else f"L{layer} N{neuron}"
        acc = accent_colors[r_idx % len(accent_colors)]

        pos_idx, neg_idx, zero_idx = pack["pos_demo_idx"], pack["neg_demo_idx"], pack["zero_idx"]
        demo_alpha = pack["demo_alpha"]
        t_show = min(4, pack["base_obs"].shape[0] - 1)
        base_yx = pack["base_obs"][t_show].T
        pos_yx = pack["steered_obs"][pos_idx, t_show].T
        neg_yx = pack["steered_obs"][neg_idx, t_show].T
        ctrl_yx = pack["ctrl_obs"][pos_idx, t_show].T
        delta_yx = pos_yx - base_yx
        du_yx = np.swapaxes(pack["steered_vel"][pos_idx, t_show] - pack["steered_vel"][zero_idx, t_show], 0, 1)

        st_prev = (pack["base_struct"][t_show - 1].T if t_show > 0 else pack["init_struct"].T) if obs == "temporal_rate" else None
        st_base = pack["base_struct"][t_show].T if obs == "temporal_rate" else None
        st_pos = pack["steered_struct"][pos_idx, t_show].T if (obs == "temporal_rate" and pack["steered_struct"] is not None) else None

        pool = np.concatenate([base_yx.ravel(), pos_yx.ravel(), neg_yx.ravel()])
        vmin, vmax = float(np.percentile(pool, 2)), float(np.percentile(pool, 98))
        if guide["signed"]:
            vlim = max(abs(vmin), abs(vmax), 1e-4)
            vmin, vmax = -vlim, vlim
        else:
            vmin = max(0.0, vmin)
            vmax = max(vmax, vmin + 1e-4)

        slope_sign = float(pack["steered_means"][pack["pos2_idx"], 0] - pack["base_means"][0])
        if n_meta and abs(n_meta.get("operating_target_shift", 0.0)) > 0:
            slope_sign = float(n_meta["operating_target_shift"])
        polarity = describe_neuron_polarity(obs, slope_sign)
        y_slice, _ = _best_slice_y_and_zoom_box(delta_yx)

        # Col 0: Plain-English Reading Card
        ax_txt = fig.add_subplot(gs[r_idx, 0])
        ax_txt.set_facecolor("#f8fafc")
        for sp_k, sp_v in ax_txt.spines.items():
            sp_v.set_color(acc if sp_k == "left" else "#cbd5e1")
            sp_v.set_linewidth(4.5 if sp_k == "left" else 1.0)
        ax_txt.set_xticks([])
        ax_txt.set_yticks([])
        z_rn = float(n_meta.get("vs_random_neurons", {}).get("z_score", 0.0))
        m_ctrl = int(n_meta.get("vs_random_neurons", {}).get("m", 100))
        ood_z = ((n_meta.get("ood_transfer") or {}).get("vs_random_neurons") or {}).get("z_score")
        ood_s = f" | OOD z={ood_z:+.1f}" if ood_z is not None and np.isfinite(ood_z) else ""

        qty_wrapped = textwrap.fill(f"Quantity: {guide['layman_name']} ({guide['symbol']})", width=44)
        eff_wrapped = textwrap.fill(f"Effect: {polarity['alpha_pos_text']}", width=44)
        ax_txt.text(0.05, 0.92, f"L{layer} N{neuron} · {nickname}", fontsize=10.3, fontweight="bold", color=acc, va="top", transform=ax_txt.transAxes)
        ax_txt.text(0.05, 0.78, qty_wrapped, fontsize=8.4, fontweight="bold", color="#0f172a", va="top", transform=ax_txt.transAxes)
        ax_txt.text(0.05, 0.61, f"Colors:\n  {guide['pos_label']}\n  {guide['neg_label']}", fontsize=8.0, color="#334155", va="top", transform=ax_txt.transAxes)
        ax_txt.text(0.05, 0.37, eff_wrapped, fontsize=8.0, color="#0f172a", va="top", transform=ax_txt.transAxes)
        ax_txt.text(
            0.05,
            0.13,
            f"Audited: z={z_rn:+.1f} vs M={m_ctrl} random ctrls{ood_s}",
            fontsize=7.6,
            fontweight="bold",
            color="#ffffff",
            va="top",
            transform=ax_txt.transAxes,
            bbox=dict(boxstyle="round,pad=0.3", fc=acc, ec="none"),
        )

        # Col 1: Steered + Unsteered Overlap (2:1 natural tank)
        ax_ov = fig.add_subplot(gs[r_idx, 1])
        im = ax_ov.imshow(pos_yx, origin="lower", aspect="equal", cmap=guide["colormap"], vmin=vmin, vmax=vmax)
        _draw_overlap_annotations(
            ax_ov, base_yx, pos_yx, obs, du_yx=du_yx, struct_prev_yx=st_prev, struct_base_yx=st_base, struct_steered_yx=st_pos
        )
        if obs in ("vel_x", "vel_y"):
            ax_ov.axhline(y_slice, color="#22d3ee", ls="--", lw=1.3)
        ov_sub = "Plume Trail: Cyan=t−1 · White=Base · Lime=Steered" if obs == "temporal_rate" else f"Steered (+{demo_alpha:g}σ) Overlapped with Base"
        ax_ov.set_title(
            f"Steered (+{demo_alpha:g}σ) + Unsteered Overlap" if r_idx == 0 else ov_sub,
            fontsize=9.0,
            fontweight="bold",
        )
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])
        plt.colorbar(im, ax=ax_ov, fraction=0.030, pad=0.03)

        # Col 2: Most legible direct difference curve (1D slice for velocity, Tank Mean over Time t=1..10 for vorticity & clock!)
        ax_1d = fig.add_subplot(gs[r_idx, 2])
        if obs in ("vel_x", "vel_y"):
            x_c = np.arange(base_yx.shape[1])
            ax_1d.fill_between(x_c, base_yx[y_slice], pos_yx[y_slice], color="#ef4444", alpha=0.22)
            ax_1d.fill_between(x_c, base_yx[y_slice], neg_yx[y_slice], color="#2563eb", alpha=0.22)
            ax_1d.plot(x_c, base_yx[y_slice], "--", color="#1e293b", lw=1.5, label="Unsteered (α=0)")
            ax_1d.plot(x_c, pos_yx[y_slice], "-", color="#dc2626", lw=1.8, label=f"+{demo_alpha:g}σ")
            ax_1d.plot(x_c, neg_yx[y_slice], "-", color="#2563eb", lw=1.8, label=f"−{demo_alpha:g}σ")
            ax_1d.plot(x_c, ctrl_yx[y_slice], ":", color="#9333ea", lw=1.2, label="Rand Ctrl")
            ax_1d.set_title(
                "Overlapped 1D Slice (Shaded = Exact Δ)" if r_idx == 0 else f"Overlapped 1D Slice (Row y={y_slice})",
                fontsize=9.0,
                fontweight="bold",
            )
            ax_1d.set_xlabel("Tank Width (x)", fontsize=8.0)
            ax_1d.set_ylabel(guide["symbol"], fontsize=8.2)
        else:
            ts = np.arange(1, pack["base_obs"].shape[0] + 1)
            bm = pack["base_means"]
            pm = pack["steered_means"][pos_idx]
            nm = pack["steered_means"][neg_idx]
            cm = pack["ctrl_means"][pos_idx]
            ax_1d.fill_between(ts, bm, pm, color="#ef4444", alpha=0.20)
            ax_1d.fill_between(ts, bm, nm, color="#2563eb", alpha=0.20)
            ax_1d.plot(ts, bm, "--", color="#1e293b", lw=1.6, label="Unsteered (α=0)")
            ax_1d.plot(ts, pm, "o-", color="#dc2626", lw=1.9, ms=3.5, label=f"+{demo_alpha:g}σ")
            ax_1d.plot(ts, nm, "s-", color="#2563eb", lw=1.9, ms=3.5, label=f"−{demo_alpha:g}σ")
            ax_1d.plot(ts, cm, ":", color="#9333ea", lw=1.5, label="Rand Ctrl")
            ax_1d.set_title(f"Tank Average Over Time (t=1..{len(ts)})", fontsize=9.0, fontweight="bold")
            ax_1d.set_xlabel("Simulation Step t", fontsize=8.0)
            ax_1d.set_ylabel(f"Mean {guide['symbol']}", fontsize=8.2)
        ax_1d.legend(fontsize=6.8, loc="best", ncol=2)
        ax_1d.grid(True, alpha=0.25)

        # Col 3: Knob alpha -> Delta Quantity Dose-Response Curve
        ax_dr = fig.add_subplot(gs[r_idx, 3])
        dc = n_meta.get("dose_curve", [])
        c_p95 = float(n_meta.get("vs_random_neurons", {}).get("control_p95", 0.0))
        if dc:
            ax_dr.fill_between(
                [d["alpha"] for d in dc],
                [d["target_shift_ci"]["ci_low"] for d in dc],
                [d["target_shift_ci"]["ci_high"] for d in dc],
                color=acc,
                alpha=0.22,
            )
            ax_dr.plot([d["alpha"] for d in dc], [d["target_shift_ci"]["mean"] for d in dc], "o-", color=acc, lw=2.2, ms=4.5, label="Audited (±3σ)")
        if pack["is_sweep"]:
            sw_d = (pack["steered_means"][:, 0] - pack["base_means"][0]).tolist()
            ax_dr.plot(pack["alphas"], sw_d, "d--", color="#ea580c", lw=1.3, ms=3.5, label="Extended Sweep")
        if c_p95 > 0:
            ax_dr.axhspan(-c_p95, c_p95, color="#e11d48", alpha=0.15, label="Rand Ctrl p95")
        ax_dr.axhline(0.0, ls=":", color="#475569", lw=0.9)
        ax_dr.axvline(0.0, ls=":", color="#475569", lw=0.9)
        ax_dr.set_title("Knob α → Δ Quantity (vs Random Ctrls)" if r_idx == 0 else f"Monotonicity ρ={n_meta.get('monotonicity_spearman_rho',0):+.2f}", fontsize=9.2, fontweight="bold")
        ax_dr.set_ylabel(f"Δ {guide['symbol']}", fontsize=8.2)
        if r_idx == n_rows - 1:
            ax_dr.set_xlabel("Steering Scalar α (σ units)", fontsize=8.5)
        ax_dr.legend(fontsize=6.6, loc="best")
        ax_dr.grid(True, alpha=0.25)

    fig.suptitle(
        f"Visual Guide for Non-Physicists: How Single Native Neurons Steer GPhyT-{main_variant} Fluid Simulations\n"
        f"Read Left → Right:  (1) What the quantity means  →  (2) Steered overlapped on Unsteered  →  (3) Overlapped 1D slice gap  →  (4) Exact Knob α → Δ Quantity curve",
        fontsize=12.8,
        fontweight="bold",
        color="#0f172a",
    )
    _safe_savefig(out_png, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return out_png
