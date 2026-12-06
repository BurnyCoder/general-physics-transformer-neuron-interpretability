"""
Optional local live-GPU FastAPI server for arbitrary continuous-alpha & click-patch steering.

Global context:
    Serves the static `site/` directory at `http://127.0.0.1:<port>` while
    exposing `/api/live_status` and `/api/live_steer`. When `site/steering_lab.js`
    detects `/api/live_status` is reachable locally, it unlocks arbitrary float
    steering scalars `alpha` (outside the 13 precomputed static steps) and
    click-anywhere localized 2x2 patch steering directly on the user's GPU.
    When hosted statically on GitHub Pages, the frontend falls back seamlessly
    to the genuine precomputed 13-alpha `GPhyT-XL` packs.
"""

from __future__ import annotations

import inspect
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gphyt_interp.config import InterpConfig
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.model_loader import load_gphyt_model
from gphyt_interp.steering_viz_data import _build_center_patch_mask, _downsample_2d
from gphyt_interp.viz_metadata import (
    extract_observable_2d_field,
    extract_structure_2d_field,
)


class LiveSteerRequest(BaseModel):
    """Validated JSON payload for `/api/live_steer`."""

    layer: int = Field(..., ge=0, le=64)
    neuron: int = Field(..., ge=0, le=65536)
    observable: str
    dataset: str = "rayleigh_benard"
    alpha: float = Field(..., ge=-50.0, le=50.0)
    steps: int = Field(default=6, ge=1, le=15)
    local_patch: bool = False
    patch_xy: Optional[Tuple[float, float]] = None  # Normalized (x, y) in [0, 1]^2


def create_steering_lab_app(
    model: nn.Module,
    windows_by_dataset: Dict[str, TrajectoryWindow],
    neuron_stds: Dict[Tuple[int, int], float],
    device: torch.device,
    dtype: torch.dtype,
    variant: str,
    site_dir: Optional[Path] = None,
    vis_xy: Tuple[int, int] = (128, 64),
    quiver_xy: Tuple[int, int] = (24, 12),
) -> FastAPI:
    """Build the FastAPI live steering server with injected model & scene windows (testable on CPU/GPU)."""
    fa_kwargs: Dict[str, Any] = {"title": "GPhyT Live Interactive Physics Neuron Steering Lab"}
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        fa_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}
    app = FastAPI(**fa_kwargs)
    gpu_lock = threading.Lock()
    base_cache: Dict[Tuple[str, int], np.ndarray] = {}

    @torch.inference_mode()
    def _run_rollout(
        win: TrajectoryWindow,
        steps: int,
        setup_fn=None,
        first_step_only: bool = False,
    ) -> np.ndarray:
        x_ar = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        frames: List[np.ndarray] = []
        if first_step_only:
            for sk in range(steps):
                if sk == 0 and setup_fn is not None:
                    with temporary_hooks(model) as hm:
                        setup_fn(hm)
                        yn = model(x_ar)
                else:
                    yn = model(x_ar)
                frames.append(yn[0, 0].detach().float().cpu().numpy())
                x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
        else:
            with temporary_hooks(model) as hm:
                if setup_fn is not None:
                    setup_fn(hm)
                for _ in range(steps):
                    yn = model(x_ar)
                    frames.append(yn[0, 0].detach().float().cpu().numpy())
                    x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
        return np.stack(frames, axis=0).astype(np.float32)

    @app.get("/api/live_status")
    def live_status() -> Dict[str, Any]:
        return {
            "online": True,
            "variant": variant,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
            "datasets": sorted(windows_by_dataset.keys()),
        }

    @app.post("/api/live_steer")
    def live_steer(req: LiveSteerRequest) -> Dict[str, Any]:
        if req.dataset not in windows_by_dataset:
            raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset}' not loaded.")
        num_layers = len(model.attention_blocks)
        if req.layer >= num_layers:
            raise HTTPException(status_code=400, detail=f"Layer {req.layer} >= {num_layers}.")

        win = windows_by_dataset[req.dataset]
        steps = min(int(req.steps), int(win.y.shape[0]) if win.y.ndim == 4 else int(req.steps))
        n_std = float(neuron_stds.get((req.layer, req.neuron), 0.35))
        delta_n = float(req.alpha * n_std)

        with gpu_lock:
            _, _, _, down_lin = get_mlp_modules(model, req.layer)
            w_down = down_lin.weight.detach().float()
            d_mlp = int(w_down.shape[1])
            if req.neuron >= d_mlp:
                raise HTTPException(status_code=400, detail=f"Neuron {req.neuron} >= {d_mlp}.")
            ctrl_n = int((req.neuron + 137) % d_mlp)
            norm_ratio = float(w_down[:, req.neuron].norm().item()) / (float(w_down[:, ctrl_n].norm().item()) + 1e-12)
            delta_c = float(delta_n * norm_ratio)

            cache_key = (req.dataset, steps)
            if cache_key not in base_cache:
                base_cache[cache_key] = _run_rollout(win, steps, setup_fn=None)
            base_frames = base_cache[cache_key]

            patch_box = None
            spatial_mask = None
            if req.local_patch:
                x0 = win.x.unsqueeze(0).to(device=device, dtype=dtype)
                spatial_mask, patch_box = _build_center_patch_mask(model, req.layer, x0, patch_xy=req.patch_xy)

            if abs(req.alpha) < 1e-9:
                s_frames = base_frames
                c_frames = base_frames
            else:
                s_frames = _run_rollout(
                    win,
                    steps,
                    setup_fn=lambda hm: hm.intervene_steer_neurons(
                        req.layer, [req.neuron], [delta_n], mode="add", spatial_mask=spatial_mask
                    ),
                    first_step_only=bool(req.local_patch),
                )
                c_frames = _run_rollout(
                    win,
                    steps,
                    setup_fn=lambda hm: hm.intervene_steer_neurons(
                        req.layer, [ctrl_n], [delta_c], mode="add", spatial_mask=spatial_mask
                    ),
                    first_step_only=bool(req.local_patch),
                )

        is_finite = bool(np.isfinite(s_frames).all() and np.isfinite(c_frames).all())
        base_max = max(float(np.abs(base_frames).max()), 1e-3)
        max_abs_ratio = float(np.abs(s_frames).max() / base_max) if is_finite else float("inf")
        if not is_finite:
            s_frames = np.nan_to_num(s_frames, nan=0.0, posinf=0.0, neginf=0.0)
            c_frames = np.nan_to_num(c_frames, nan=0.0, posinf=0.0, neginf=0.0)

        last_inp = win.x[-1].detach().float().cpu().numpy()
        base_2d = extract_observable_2d_field(base_frames, req.observable, prev_frame=last_inp)
        steered_2d = extract_observable_2d_field(s_frames, req.observable, prev_frame=last_inp)
        ctrl_2d = extract_observable_2d_field(c_frames, req.observable, prev_frame=last_inp)

        # Transpose downsampled grids to `(T, Y, X)` matching the static web pack convention.
        base_vis = np.swapaxes(_downsample_2d(base_2d, vis_xy), -2, -1)
        steered_vis = np.swapaxes(_downsample_2d(steered_2d, vis_xy), -2, -1)
        ctrl_vis = np.swapaxes(_downsample_2d(ctrl_2d, vis_xy), -2, -1)

        s_delta = steered_vis - base_vis
        c_delta = ctrl_vis - base_vis

        ux_s = np.swapaxes(_downsample_2d(s_frames[..., 3], quiver_xy), -2, -1)
        uy_s = np.swapaxes(_downsample_2d(s_frames[..., 4], quiver_xy), -2, -1)
        ux_b = np.swapaxes(_downsample_2d(base_frames[..., 3], quiver_xy), -2, -1)
        uy_b = np.swapaxes(_downsample_2d(base_frames[..., 4], quiver_xy), -2, -1)
        du_quiv = np.stack([ux_s - ux_b, uy_s - uy_b], axis=-1)

        resp: Dict[str, Any] = {
            "layer": req.layer,
            "neuron": req.neuron,
            "ctrl_neuron": ctrl_n,
            "observable": req.observable,
            "dataset": req.dataset,
            "alpha": float(req.alpha),
            "steps": steps,
            "local_patch": bool(req.local_patch),
            "patch_box": patch_box,
            "is_finite": is_finite,
            "max_abs_ratio": max_abs_ratio if np.isfinite(max_abs_ratio) else 999.0,
            "nx": vis_xy[0],
            "ny": vis_xy[1],
            "qx": quiver_xy[0],
            "qy": quiver_xy[1],
            "base_means": base_2d.mean(axis=(1, 2)).astype(float).tolist(),
            "steered_means": steered_2d.mean(axis=(1, 2)).astype(float).tolist(),
            "ctrl_means": ctrl_2d.mean(axis=(1, 2)).astype(float).tolist(),
            "steered_delta_yx": np.round(s_delta, 5).tolist(),
            "ctrl_delta_yx": np.round(c_delta, 5).tolist(),
            "delta_quiver_yx": np.round(du_quiv, 5).tolist(),
        }
        if req.observable == "temporal_rate":
            st_struct = np.swapaxes(
                _downsample_2d(extract_structure_2d_field(s_frames, req.dataset), vis_xy), -2, -1
            )
            resp["steered_struct_yx"] = np.round(st_struct, 4).tolist()
        return resp

    if site_dir is not None and site_dir.exists():
        app.mount("/", StaticFiles(directory=str(site_dir), html=True), name="site")

    return app


def create_live_steering_app_from_config(
    cfg: InterpConfig,
    variant: str = "XL",
    dtype_name: str = "bfloat16",
    rollout_steps: int = 10,
) -> FastAPI:
    """Load locked `GPhyT` checkpoint + held-out scene windows and create the live steering FastAPI app."""
    from gphyt_interp.pipeline import load_curated_splits, load_ood_all_windows

    verified_path = cfg.results_dir / f"run1_steering_verified_{variant}.json"
    neuron_stds: Dict[Tuple[int, int], float] = {}
    if verified_path.exists():
        vdata = json.loads(verified_path.read_text(encoding="utf-8"))
        for r in vdata.get("verified_neurons", []):
            neuron_stds[(int(r["layer"]), int(r["neuron"]))] = float(r["neuron_std"])

    windows: Dict[str, TrajectoryWindow] = {}
    for ds_name in ("rayleigh_benard", "shear_flow"):
        sp = load_curated_splits(
            cfg, datasets=[ds_name], n_steps_output=rollout_steps, max_windows_per_traj=1, normalization="zscore"
        )
        if sp["test"]:
            windows[ds_name] = sp["test"][0]
    ood_wins = load_ood_all_windows(
        cfg,
        ood_datasets=["turbulent_radiative_layer_2D"],
        n_steps_output=rollout_steps,
        max_windows_per_traj=1,
        normalization="zscore",
    )
    if ood_wins:
        windows["turbulent_radiative_layer_2D"] = ood_wins[0]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    return create_steering_lab_app(
        model=model,
        windows_by_dataset=windows,
        neuron_stds=neuron_stds,
        device=device,
        dtype=dtype,
        variant=variant,
        site_dir=cfg.site_dir,
    )
