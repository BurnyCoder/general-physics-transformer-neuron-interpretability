"""
The Well HDF5 multi-physics loader, trajectory-disjoint splits, and synthetic PDE probes.

Global context:
    Downloads curated test HDF5 files from Hugging Face (`polymathic-ai`,
    Ohana et al., 2024, arXiv:2412.00568), maps fields into GPhyT's unified
    5-channel layout `[pressure, density, temperature, vel_x, vel_y]` resized to
    `(256, 128)`, enforces strict trajectory-disjoint Discovery/Validation/Test
    splits (zero leakage), and generates analytical PDE counterfactual stimuli.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Import config FIRST so `.env` (HF_HUB_DISABLE_XET / HF_HUB_CACHE) loads before huggingface_hub!
from gphyt_interp.config import CURATED_WELL_DATASETS, DATASET_FIELDS
from huggingface_hub import hf_hub_download


def dataset_file_names(dataset_name: str, file_set: str = "study") -> List[str]:
    """Return the allow-listed relative HDF5 paths of one Well dataset for a file set.

    Local explanation:
        `file_set="study"` -> `CURATED_WELL_DATASETS[ds]["files"]` (exact files of the original study);
        `file_set="replication"` -> `["replication_files"]` (fresh files for the 2026-12-06 H6 replication).
    Global context:
        Every loader goes through this allow-list instead of globbing the data folder, so downloading
        new files can never silently re-partition the trajectory-disjoint splits of earlier results.
    """
    if dataset_name not in CURATED_WELL_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Options: {list(CURATED_WELL_DATASETS)}")
    key = {"study": "files", "replication": "replication_files"}.get(file_set)
    if key is None:
        raise ValueError(f"Unknown file_set '{file_set}'. Options: study, replication")
    return [str(r) for r in CURATED_WELL_DATASETS[dataset_name].get(key, [])]


def resolve_dataset_files(dataset_name: str, data_dir: Path, file_set: str = "study") -> List[Path]:
    """Return the sorted local paths of an allow-listed file set, raising if any file is missing.

    Local explanation:
        Sorting reproduces the order of the old `sorted(test_dir.glob("*.hdf5"))` loader, which fixes the
        global trajectory ids that `partition_trajectories` permutes. A missing file raises instead of
        silently changing the split.
    """
    paths = sorted(data_dir / dataset_name / rel for rel in dataset_file_names(dataset_name, file_set))
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{dataset_name} ({file_set}) is missing {missing}; run download_well_dataset_files(..., file_set='{file_set}')"
        )
    return paths


def download_well_dataset_files(dataset_name: str, data_dir: Path, file_set: str = "study") -> List[Path]:
    """Download one allow-listed file set of a Well dataset plus its `stats.yaml` (skips files already present)."""
    spec = CURATED_WELL_DATASETS[dataset_name]
    repo_id = str(spec["hf_repo"])
    ds_root = data_dir / dataset_name
    ds_root.mkdir(parents=True, exist_ok=True)

    # Download stats.yaml first for reference dataset normalization constants.
    stats_rel = str(spec["stats_file"])
    if not (ds_root / stats_rel).exists():
        hf_hub_download(repo_id=repo_id, filename=stats_rel, repo_type="dataset", local_dir=str(ds_root))

    for rel_path in dataset_file_names(dataset_name, file_set):
        if not (ds_root / rel_path).exists():
            hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", local_dir=str(ds_root))
    return resolve_dataset_files(dataset_name, data_dir, file_set)


def partition_trajectories(
    n_trajectories: int,
    ratios: Tuple[float, float, float] = (0.50, 0.20, 0.30),
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Deterministically partition trajectory indices into disjoint discovery/val/test sets.

    Global context:
        Splitting strictly by independent simulation trajectory (never by time
        window) guarantees zero temporal leakage between neuron discovery,
        hyperparameter/candidate selection, and held-out hypothesis evaluation.
    """
    if n_trajectories < 3:
        raise ValueError(f"Need at least 3 trajectories to split; got {n_trajectories}")
    r_disc, r_val, r_test = ratios
    if not math.isclose(r_disc + r_val + r_test, 1.0, rel_tol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0; got {ratios}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_trajectories).tolist()

    # Guarantee at least 1 trajectory in every split even for small datasets.
    n_disc = max(1, int(round(n_trajectories * r_disc)))
    n_val = max(1, int(round(n_trajectories * r_val)))
    if n_disc + n_val >= n_trajectories:
        n_disc = max(1, n_trajectories - 2)
        n_val = 1

    return {
        "discovery": sorted(perm[:n_disc]),
        "val": sorted(perm[n_disc : n_disc + n_val]),
        "test": sorted(perm[n_disc + n_val :]),
    }


def _resize_fields(arr: torch.Tensor, target_hw: Tuple[int, int] = (256, 128)) -> torch.Tensor:
    """Spatially resize tensor `(T, H, W, C)` to `(T, target_H, target_W, C)` via bilinear interpolation.

    Local explanation:
        Handles Well datasets whose native resolution differs from GPhyT's
        fixed `(256, 128)` domain (e.g., `512x128` in Rayleigh-Benard or
        `512x256` in shear flow), matching GPhyT's spatial dimensions cleanly.
    """
    t, h, w, c = arr.shape
    if (h, w) == target_hw:
        return arr
    # Permute to NCHW for `F.interpolate`, then restore THWC layout.
    x = arr.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1).contiguous()


@dataclass
class TrajectoryWindow:
    """Single `(x_input, y_target)` physics prompt window with trajectory provenance."""

    x: torch.Tensor  # (4, 256, 128, 5)
    y: torch.Tensor  # (n_out, 256, 128, 5)
    dataset_name: str
    trajectory_id: int  # Global unique trajectory ID within dataset for clustered stats
    time_idx: int
    dt_stride: int
    active_channels: Tuple[int, ...]

    @property
    def unique_traj_key(self) -> str:
        """Globally unique trajectory identifier across multi-dataset pools (prevents ID collision)."""
        return f"{self.dataset_name}:{self.trajectory_id}"


class WellPhysicsSplitDataset:
    """Lightweight, random-access loader over trajectory-disjoint Well HDF5 files.

    Global context:
        Maps HDF5 `t0_fields` and `t1_fields` directly into GPhyT's canonical
        5 channels `[pressure, density, temperature, vel_x, vel_y]`—mapping
        `buoyancy` -> `density` for `rayleigh_benard` per GPhyT's `DATASET_FIELDS`
        convention—and supports both per-sample instance normalization (matching
        GPhyT's zero-shot normalization in `PhysicsDataset.normalize_data`) and
        dataset `stats.yaml` z-score normalization.
    """

    def __init__(
        self,
        dataset_name: str,
        hdf5_paths: Sequence[Path],
        split: str = "test",
        split_ratios: Tuple[float, float, float] = (0.50, 0.20, 0.30),
        seed: int = 42,
        n_steps_input: int = 4,
        n_steps_output: int = 1,
        dt_stride: int = 1,
        target_hw: Tuple[int, int] = (256, 128),
        normalization: str = "zscore",
        stats_path: Optional[Path] = None,
        max_windows_per_traj: Optional[int] = None,
        transpose_if_wider: bool = True,
    ) -> None:
        if split not in ("discovery", "val", "test", "all"):
            raise ValueError(f"Invalid split '{split}'")
        self.dataset_name = dataset_name
        self.hdf5_paths = [Path(p) for p in hdf5_paths]
        self.split = split
        self.n_steps_input = n_steps_input
        self.n_steps_output = n_steps_output
        self.dt_stride = dt_stride
        self.target_hw = target_hw
        self.normalization = normalization
        self.transpose_if_wider = transpose_if_wider
        self.active_channels = DATASET_FIELDS.get(dataset_name, (0, 1, 2, 3, 4))
        self.stats = self._load_stats(stats_path) if stats_path and stats_path.exists() else None

        # Index every trajectory across all HDF5 files in this dataset.
        self._traj_catalog: List[Tuple[Path, int, int]] = []  # (path, local_traj_idx, n_steps)
        for p in self.hdf5_paths:
            with h5py.File(p, "r") as f:
                n_traj, n_steps = self._infer_traj_shape(f)
                for local_idx in range(n_traj):
                    self._traj_catalog.append((p, local_idx, n_steps))

        if split == "all":
            self.trajectory_ids: List[int] = list(range(len(self._traj_catalog)))
        else:
            splits = partition_trajectories(len(self._traj_catalog), ratios=split_ratios, seed=seed)
            self.trajectory_ids = splits[split]

        # Precompute valid `(global_traj_id, start_t)` windows strictly inside this split.
        total_span = (n_steps_input + n_steps_output - 1) * dt_stride + 1
        self.windows: List[Tuple[int, int]] = []
        rng = np.random.default_rng(seed + {"discovery": 1, "val": 2, "test": 3, "all": 4}[split])
        for gid in self.trajectory_ids:
            _, _, n_steps = self._traj_catalog[gid]
            max_t0 = n_steps - total_span
            if max_t0 < 0:
                continue
            valid_t0s = list(range(0, max_t0 + 1))
            if max_windows_per_traj is not None and len(valid_t0s) > max_windows_per_traj:
                if max_windows_per_traj == 1:
                    # Single-window rollout evaluation picks the trajectory midpoint (developed physics)
                    # rather than t0=0 (where Rayleigh-Benard starts quiescent with u_x = u_y = 0).
                    valid_t0s = [valid_t0s[len(valid_t0s) // 2]]
                else:
                    chosen = np.linspace(0, len(valid_t0s) - 1, max_windows_per_traj, dtype=int)
                    valid_t0s = [valid_t0s[int(i)] for i in chosen]
            for t0 in valid_t0s:
                self.windows.append((gid, t0))
        # Deterministic ordering (no accidental reliance on RNG state).
        _ = rng

    @staticmethod
    def _load_stats(stats_path: Path) -> Dict[str, Any]:
        with stats_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _infer_traj_shape(f: h5py.File) -> Tuple[int, int]:
        """Inspect `t0_fields` or `t1_fields` to read `(n_trajectories, n_steps)`."""
        for group_name in ("t0_fields", "t1_fields"):
            if group_name in f and len(f[group_name].keys()) > 0:
                first_key = next(iter(f[group_name].keys()))
                shape = f[group_name][first_key].shape
                return int(shape[0]), int(shape[1])
        raise ValueError("HDF5 file missing `t0_fields` and `t1_fields`")

    def _read_canonical_5ch(self, f: h5py.File, local_traj: int, t_slice: slice) -> torch.Tensor:
        """Read `(T, H, W, 5)` ordered as `[pressure, density, temperature, vel_x, vel_y]`."""
        t0 = f["t0_fields"] if "t0_fields" in f else {}
        t1 = f["t1_fields"] if "t1_fields" in f else {}

        # Determine native spatial shape from velocity, momentum (divided by density), or first scalar field.
        if "velocity" in t1:
            vel = np.asarray(t1["velocity"][local_traj, t_slice], dtype=np.float32)  # (T, H, W, 2)
            t_len, h, w = vel.shape[:3]
        elif "momentum" in t1:
            # Compressible Euler Well datasets store conserved momentum `rho * u`; recover
            # physical velocity `u = momentum / density` matching GPhyT's `[p, rho, T, u_x, u_y]` layout.
            mom = np.asarray(t1["momentum"][local_traj, t_slice], dtype=np.float32)  # (T, H, W, 2)
            t_len, h, w = mom.shape[:3]
            if "density" in t0:
                rho_raw = np.asarray(t0["density"][local_traj, t_slice], dtype=np.float32)
                vel = mom / np.maximum(rho_raw, 1e-4)[..., None]
            else:
                vel = mom
        else:
            first_key = next(iter(t0.keys()))
            sample = np.asarray(t0[first_key][local_traj, t_slice], dtype=np.float32)
            t_len, h, w = sample.shape[:3]
            vel = np.zeros((t_len, h, w, 2), dtype=np.float32)

        out = np.zeros((t_len, h, w, 5), dtype=np.float32)

        # Channel 0: pressure
        if "pressure" in t0:
            out[..., 0] = np.asarray(t0["pressure"][local_traj, t_slice], dtype=np.float32)

        # Channel 1: density (or buoyancy in Rayleigh-Benard per GPhyT DATASET_FIELDS)
        if "density" in t0:
            out[..., 1] = np.asarray(t0["density"][local_traj, t_slice], dtype=np.float32)
        elif "buoyancy" in t0:
            out[..., 1] = np.asarray(t0["buoyancy"][local_traj, t_slice], dtype=np.float32)

        # Channel 2: temperature
        if "temperature" in t0:
            out[..., 2] = np.asarray(t0["temperature"][local_traj, t_slice], dtype=np.float32)

        # Channels 3-4: velocity x, y
        out[..., 3] = vel[..., 0]
        out[..., 4] = vel[..., 1]

        tensor = torch.from_numpy(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0))
        # Align long spatial axis with GPhyT dim 1 (256) when native grid has dim1 < dim2,
        # swapping velocity components (vel_x <-> vel_y) to preserve physical vector orientation.
        self._did_transpose = False
        if self.transpose_if_wider and tensor.shape[1] < tensor.shape[2] and self.target_hw[0] > self.target_hw[1]:
            tensor = tensor.permute(0, 2, 1, 3).contiguous()
            vx = tensor[..., 3].clone()
            vy = tensor[..., 4].clone()
            tensor[..., 3] = vy
            tensor[..., 4] = vx
            self._did_transpose = True
        return _resize_fields(tensor, self.target_hw)

    def _normalize(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize input/target pair identically to GPhyT (`PhysicsDataset.normalize_data`).

        Local explanation:
            When `normalization="instance"`, computes mean/std across `(T, H, W)`
            of the 4-frame input prompt per active channel (zero-padded channels
            stay strictly zero so no divide-by-zero noise is injected), and
            applies the exact same prompt statistics to `y` so future leakage is
            impossible.
        """
        if self.normalization == "none":
            return x, y
        if self.normalization == "instance":
            mean = x.mean(dim=(0, 1, 2), keepdim=True)
            std = x.std(dim=(0, 1, 2), keepdim=True)
            # Keep inactive/constant zero channels strictly 0 instead of scaling noise.
            active_mask = std > 1e-6
            safe_std = torch.where(active_mask, std + 1e-6, torch.ones_like(std))
            x_norm = torch.where(active_mask, (x - mean) / safe_std, torch.zeros_like(x))
            y_norm = torch.where(active_mask, (y - mean) / safe_std, torch.zeros_like(y))
            return x_norm, y_norm
        if self.normalization == "zscore" and self.stats is not None:
            means = self.stats.get("mean", {})
            stds = self.stats.get("std", {})
            c_mean = torch.zeros(1, 1, 1, 5, dtype=x.dtype)
            c_std = torch.ones(1, 1, 1, 5, dtype=x.dtype)
            if "pressure" in means:
                c_mean[..., 0] = float(means["pressure"])
                c_std[..., 0] = max(float(stds["pressure"]), 1e-4)
            for dens_key in ("density", "buoyancy"):
                if dens_key in means:
                    c_mean[..., 1] = float(means[dens_key])
                    c_std[..., 1] = max(float(stds[dens_key]), 1e-4)
                    break
            if "temperature" in means:
                c_mean[..., 2] = float(means["temperature"])
                c_std[..., 2] = max(float(stds["temperature"]), 1e-4)
            if "velocity" in means:
                v_m = means["velocity"]
                v_s = stds["velocity"]
                vm0 = float(v_m[0] if isinstance(v_m, list) else v_m)
                vm1 = float(v_m[1] if isinstance(v_m, list) else v_m)
                vs0 = max(float(v_s[0] if isinstance(v_s, list) else v_s), 1e-4)
                vs1 = max(float(v_s[1] if isinstance(v_s, list) else v_s), 1e-4)
                if getattr(self, "_did_transpose", False):
                    vm0, vm1 = vm1, vm0
                    vs0, vs1 = vs1, vs0
                c_mean[..., 3] = vm0
                c_mean[..., 4] = vm1
                c_std[..., 3] = vs0
                c_std[..., 4] = vs1
            elif "momentum" in means:
                # For Euler datasets storing `momentum` in `stats.yaml`, scale momentum mean/std by mean density
                # to obtain consistent velocity z-score parameters (verified 3.4x lower NMSE on GPhyT-XL).
                rho_scale = max(float(means.get("density", 1.0)), 1e-3)
                m_m = means["momentum"]
                m_s = stds["momentum"]
                vm0 = float(m_m[0] if isinstance(m_m, list) else m_m) / rho_scale
                vm1 = float(m_m[1] if isinstance(m_m, list) else m_m) / rho_scale
                vs0 = max(float(m_s[0] if isinstance(m_s, list) else m_s) / rho_scale, 1e-4)
                vs1 = max(float(m_s[1] if isinstance(m_s, list) else m_s) / rho_scale, 1e-4)
                if getattr(self, "_did_transpose", False):
                    vm0, vm1 = vm1, vm0
                    vs0, vs1 = vs1, vs0
                c_mean[..., 3] = vm0
                c_mean[..., 4] = vm1
                c_std[..., 3] = vs0
                c_std[..., 4] = vs1

            x_norm = (x - c_mean) / c_std
            y_norm = (y - c_mean) / c_std
            # Re-zero inactive channels matching GPhyT `DATASET_FIELDS`.
            for ch in range(5):
                if ch not in self.active_channels:
                    x_norm[..., ch] = 0.0
                    y_norm[..., ch] = 0.0
            return x_norm, y_norm
        return x, y

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> TrajectoryWindow:
        gid, t0 = self.windows[idx]
        path, local_traj, _ = self._traj_catalog[gid]
        n_total = self.n_steps_input + self.n_steps_output
        t_stop = t0 + n_total * self.dt_stride
        with h5py.File(path, "r") as f:
            seq = self._read_canonical_5ch(f, local_traj, slice(t0, t_stop, self.dt_stride))
        x = seq[: self.n_steps_input]
        y = seq[self.n_steps_input : n_total]
        x, y = self._normalize(x, y)
        return TrajectoryWindow(
            x=x,
            y=y,
            dataset_name=self.dataset_name,
            trajectory_id=gid,
            time_idx=t0,
            dt_stride=self.dt_stride,
            active_channels=self.active_channels,
        )


class SyntheticPhysicsGenerator:
    """Analytical PDE counterfactual probe generator (exact ground-truth physics).

    Global context:
        Provides controlled physical stimuli—Lamb-Oseen vortex, 2D planar shock,
        Kelvin-Helmholtz shear layer, buoyant thermal plume, and controlled
        time-step scaling—so we can run clean causal counterfactuals and unit
        tests with exact analytical observables (e.g., known vorticity and zero
        divergence).
    """

    def __init__(self, height: int = 256, width: int = 128, n_steps: int = 4) -> None:
        # Match GPhyT/Well axis convention: dim 1 (size `height`=256) is x, dim 2 (size `width`=128) is y.
        self.height = height
        self.width = width
        self.n_steps = n_steps
        x = torch.linspace(-1.0, 1.0, height)
        y = torch.linspace(-0.5, 0.5, width)
        self.xx, self.yy = torch.meshgrid(x, y, indexing="ij")

    def lamb_oseen_vortex(
        self,
        circulation: float = 1.0,
        core_radius: float = 0.2,
        advect_vx: float = 0.0,
        dt: float = 0.05,
    ) -> torch.Tensor:
        """Generate `(T, X, Y, 5)` divergence-free Lamb-Oseen vortex sequence.

        Local explanation:
            Tangential velocity $u_\\theta(r) = (\\Gamma / 2\\pi r)(1 - e^{-r^2/r_0^2})$
            in GPhyT's `(X, Y)` coordinates yields exact analytical vorticity
            $\\omega = \\partial_x u_y - \\partial_y u_x > 0$ for $\\Gamma > 0$ and
            identically zero divergence $\\partial_x u_x + \\partial_y u_y = 0$.
        """
        frames = []
        for step in range(self.n_steps):
            xc = advect_vx * step * dt
            dx = self.xx - xc
            dy = self.yy
            r2 = dx.pow(2) + dy.pow(2) + 1e-8
            r0_t = math.sqrt(core_radius**2 + 0.002 * step * dt)
            factor = (circulation / (2.0 * math.pi * r2)) * (1.0 - torch.exp(-r2 / (r0_t**2)))
            ux = -factor * dy
            uy = factor * dx
            # Cyclostrophic pressure depression at vortex core.
            p = -0.5 * (ux.pow(2) + uy.pow(2))
            rho = torch.zeros_like(p)
            temp = torch.zeros_like(p)
            frames.append(torch.stack([p, rho, temp, ux, uy], dim=-1))
        return torch.stack(frames, dim=0)

    def planar_shock(
        self,
        jump: float = 2.0,
        speed: float = 0.35,
        dt: float = 0.05,
        sharpness: float = 35.0,
    ) -> torch.Tensor:
        """Generate `(T, X, Y, 5)` propagating 2D planar compression shock along x (dim 1)."""
        frames = []
        for step in range(self.n_steps):
            front = -0.3 + speed * step * dt
            profile = 0.5 * (1.0 - torch.tanh(sharpness * (self.xx - front)))
            p = 0.5 + jump * profile
            rho = 0.5 + 0.8 * jump * profile
            temp = torch.zeros_like(p)
            ux = speed * profile
            uy = torch.zeros_like(p)
            frames.append(torch.stack([p, rho, temp, ux, uy], dim=-1))
        return torch.stack(frames, dim=0)

    def shear_layer(self, shear_amp: float = 1.0, wave_amp: float = 0.08, dt: float = 0.05) -> torch.Tensor:
        """Generate `(T, X, Y, 5)` Kelvin-Helmholtz shear velocity profile along x."""
        frames = []
        for step in range(self.n_steps):
            phase = 2.0 * math.pi * (self.xx + 0.3 * step * dt)
            ux = shear_amp * torch.tanh(10.0 * self.yy)
            uy = wave_amp * torch.sin(phase) * torch.exp(-12.0 * self.yy.pow(2))
            p = -0.25 * (ux.pow(2) + uy.pow(2))
            zeros = torch.zeros_like(p)
            frames.append(torch.stack([p, zeros, zeros, ux, uy], dim=-1))
        return torch.stack(frames, dim=0)

    def thermal_plume(self, buoyancy_amp: float = 1.5, rise_speed: float = 0.25, dt: float = 0.05) -> torch.Tensor:
        """Generate `(T, X, Y, 5)` rising buoyant plume along vertical y (dim 2)."""
        frames = []
        for step in range(self.n_steps):
            yc = -0.2 + rise_speed * step * dt
            r2 = self.xx.pow(2) + (self.yy - yc).pow(2)
            blob = torch.exp(-r2 / 0.04)
            rho = buoyancy_amp * blob
            uy = rise_speed * blob
            ux = -0.15 * self.xx * (self.yy - yc) * blob
            p = 0.2 * rho
            temp = torch.zeros_like(p)
            frames.append(torch.stack([p, rho, temp, ux, uy], dim=-1))
        return torch.stack(frames, dim=0)

    def multi_dt_series(self, dt_scale: float = 1.0) -> torch.Tensor:
        """Generate an identical advecting vortex stepped at controllable `dt_scale` (testing in-context dt inference)."""
        return self.lamb_oseen_vortex(circulation=1.2, core_radius=0.18, advect_vx=0.4, dt=0.04 * dt_scale)
