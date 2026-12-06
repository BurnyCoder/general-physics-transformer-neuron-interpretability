"""
Configuration, storage path resolution, and GPhyT dataset/model constants.

Global context:
    Centralizes all filesystem paths (backed by `.env` so large HDF5 physics
    files and multi-GB checkpoints reside on `D:/AI/gphyt-interp`), official
    GPhyT channel mappings (`DATASET_FIELDS` from Wiesner et al., 2025,
    arXiv:2509.13805 / `gphyt/train/model_eval.py`), and preregistered
    hyperparameters so no magic numbers are duplicated across modules.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

from dotenv import load_dotenv

# Resolve project root once relative to `src/gphyt_interp/config.py`.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
THIRD_PARTY_GPHYT: Path = PROJECT_ROOT / "third_party" / "General-Physics-Transformer"

# Load `.env` from project root if present without overriding explicit env vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def ensure_gphyt_on_path() -> None:
    """Add vendored official GPhyT repo to `sys.path` if not already present.

    Local explanation:
        Enables importing `gphyt.models.transformer.model` directly from the
        vendored copy of `FloWsnr/General-Physics-Transformer` without modifying
        its package layout or requiring a separate editable install.
    """
    path_str = str(THIRD_PARTY_GPHYT)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


# Canonical 5-channel physical layout expected by GPhyT (`train.yml`, `model_eval.py`).
CHANNEL_NAMES: Tuple[str, ...] = ("pressure", "density", "temperature", "vel_x", "vel_y")

# Active channels per dataset verbatim from `FloWsnr/General-Physics-Transformer/gphyt/train/model_eval.py`.
# Indices: 0=pressure, 1=density, 2=temperature, 3=vel_x, 4=vel_y.
DATASET_FIELDS: Dict[str, Tuple[int, ...]] = {
    "rayleigh_benard": (0, 1, 3, 4),
    "shear_flow": (0, 3, 4),
    "euler_multi_quadrants_openBC": (0, 1, 3, 4),
    "euler_multi_quadrants_periodicBC": (0, 1, 3, 4),
    "turbulent_radiative_layer_2D": (0, 1, 3, 4),
    "acoustic_scattering_inclusions": (0, 3, 4),
    "synthetic_pde": (0, 1, 2, 3, 4),
}

# Hugging Face `polymathic-ai` Well test HDF5 files used by this study.
#
# `files` = the EXACT set of files that were on disk (and therefore globbed by the loader) when the
# 2026-12-04/05 study ran. Trajectory-disjoint splits are computed over every trajectory of every
# listed file (`data_loader.partition_trajectories`), so this list must never grow: adding a file
# silently re-partitions Discovery/Validation/Test for every earlier result.
# Deviation from `reports/preregistration.md` §2.1 (logged in the 2026-12-06 audit): the study used
# 3 RB files (incl. Ra=1e6) instead of the 2 preregistered, and 9 TRL cooling times instead of 4.
#
# `replication_files` = fresh files reserved for the confirmatory H6 replication
# (`reports/preregistration-addendum-2026-12-06.md` §2.1). They are loaded ONLY by
# `--phase run5_h6_replicate` via `file_set="replication"`.
CURATED_WELL_DATASETS: Dict[str, Dict[str, object]] = {
    "turbulent_radiative_layer_2D": {
        "hf_repo": "polymathic-ai/turbulent_radiative_layer_2D",
        "regime": "ood_physics",
        "files": [
            f"data/test/turbulent_radiative_layer_tcool_{t}.hdf5"
            for t in ("0.03", "0.06", "0.10", "0.18", "0.32", "0.56", "1.00", "1.78", "3.16")
        ],
        "replication_files": [],
        "stats_file": "stats.yaml",
    },
    "rayleigh_benard": {
        "hf_repo": "polymathic-ai/rayleigh_benard",
        "regime": "in_distribution",
        "files": [
            "data/test/rayleigh_benard_Rayleigh_1e10_Prandtl_1.hdf5",
            "data/test/rayleigh_benard_Rayleigh_1e10_Prandtl_10.hdf5",
            "data/test/rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5",
        ],
        "replication_files": [
            "data/test/rayleigh_benard_Rayleigh_1e8_Prandtl_1.hdf5",
            "data/test/rayleigh_benard_Rayleigh_1e9_Prandtl_1.hdf5",
        ],
        "stats_file": "stats.yaml",
    },
    "shear_flow": {
        "hf_repo": "polymathic-ai/shear_flow",
        "regime": "in_distribution",
        "files": [
            "data/test/shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5",
            "data/test/shear_flow_Reynolds_1e4_Schmidt_1e0.hdf5",
        ],
        "replication_files": [
            "data/test/shear_flow_Reynolds_5e4_Schmidt_1e0.hdf5",
            "data/test/shear_flow_Reynolds_1e5_Schmidt_1e0.hdf5",
        ],
        "stats_file": "stats.yaml",
    },
    "euler_multi_quadrants_openBC": {
        "hf_repo": "polymathic-ai/euler_multi_quadrants_openBC",
        "regime": "ood_boundary",
        "files": [
            "data/test/euler_multi_quadrants_openBC_gamma_1.13_C3H8_16_chunk_40.hdf5",
        ],
        "replication_files": [],
        "stats_file": "stats.yaml",
    },
}

# Official Hugging Face checkpoint filenames under `flwi/Physics-Foundation-Model`.
HF_GPHYT_REPO: str = "flwi/Physics-Foundation-Model"
MODEL_VARIANTS: Dict[str, Dict[str, object]] = {
    "S": {"spec": "GPT_S", "filename": "gphyt-S.pth", "hidden_dim": 192, "mlp_dim": 768, "num_layers": 12},
    "M": {"spec": "GPT_M", "filename": "gphyt-M.pth", "hidden_dim": 768, "mlp_dim": 3072, "num_layers": 12},
    "L": {"spec": "GPT_L", "filename": "gphyt-L.pth", "hidden_dim": 1024, "mlp_dim": 4096, "num_layers": 24},
    "XL": {"spec": "GPT_XL", "filename": "gphyt-XL.pth", "hidden_dim": 1280, "mlp_dim": 5120, "num_layers": 32},
}


@dataclass
class InterpConfig:
    """Runtime configuration for paths, compute precision, splits, and seeds.

    Global context:
        Passed into every phase of `pipeline.py` so directory paths, split
        ratios, random seeds, and GPU memory limits remain consistent and
        reproducible across all experiments.
    """

    storage_root: Path = field(
        default_factory=lambda: Path(os.getenv("GPHYT_STORAGE_ROOT", str(PROJECT_ROOT / "storage")))
    )
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("GPHYT_DATA_DIR", str(PROJECT_ROOT / "storage" / "data")))
    )
    ckpt_dir: Path = field(
        default_factory=lambda: Path(os.getenv("GPHYT_CKPT_DIR", str(PROJECT_ROOT / "storage" / "checkpoints")))
    )
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    site_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "site")
    seed: int = field(default_factory=lambda: int(os.getenv("GPHYT_DEFAULT_SEED", "42")))
    dashboard_port: int = field(default_factory=lambda: int(os.getenv("GPHYT_DASHBOARD_PORT", "8765")))
    # Preregistered trajectory-disjoint split ratios (50% discovery / 20% val / 30% test).
    split_ratios: Tuple[float, float, float] = (0.50, 0.20, 0.30)
    # Canonical GPhyT input tensor shape `(T=4, H=256, W=128)` and patch `(1, 16, 16)`.
    img_size: Tuple[int, int, int] = (4, 256, 128)
    patch_size: Tuple[int, int, int] = (1, 16, 16)
    vram_limit_gb: float = 7.2
    hf_collection_slug: str = "BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c"

    def ensure_dirs(self) -> None:
        """Create required output and cache directories on disk if missing."""
        for d in (
            self.storage_root,
            self.data_dir,
            self.ckpt_dir,
            self.results_dir,
            self.reports_dir,
            self.logs_dir,
            self.site_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
