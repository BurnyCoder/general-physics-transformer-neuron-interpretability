"""
Duplicate-trajectory check over every Well HDF5 file this project uses (study + replication file sets).

Global context:
    The Hugging Face copy of The Well's `shear_flow` is v1.0. Its dataset card warns that about 80% of its
    validation and test trajectories are exact copies of training trajectories (same PDE parameters, same
    initial condition): https://huggingface.co/datasets/polymathic-ai/shear_flow . We only have test-split
    files on disk, so we cannot test test-vs-train overlap. What we CAN test is whether any trajectory
    appears twice among the files we use. A duplicate there would put the same trajectory into two of our
    trajectory-disjoint splits (Discovery / Validation / Test) or into both the study and the replication.

Method:
    A trajectory's fingerprint is the SHA-256 of the raw bytes of its first and last time frame, over every
    field of the Well layout (`t0_fields`, `t1_fields`, `t2_fields`; HDF5 shape `(n_traj, n_t, x, y[, d])`,
    Ohana et al. 2024, arXiv:2412.00568). "Exact copy" in the card means the same initial condition and the
    same PDE parameters, so identical first frames are necessary and identical last frames confirm it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py

from gphyt_interp.config import CURATED_WELL_DATASETS
from gphyt_interp.data_loader import resolve_dataset_files

# The three tensor-order groups of The Well's HDF5 layout (scalars, vectors, tensors).
FIELD_GROUPS = ("t0_fields", "t1_fields", "t2_fields")


def trajectory_fingerprints(path: Path) -> List[str]:
    """SHA-256 fingerprint of each trajectory in one Well HDF5 file (first + last frame of every field)."""
    with h5py.File(path, "r") as f:
        # Every field dataset in the three groups, in a fixed (sorted) order so the hash is reproducible.
        fields = [f[g][k] for g in FIELD_GROUPS if g in f for k in sorted(f[g].keys())]
        n_traj = int(fields[0].shape[0])
        out = []
        for i in range(n_traj):
            h = hashlib.sha256()
            for ds in fields:
                # Index 0 and -1 on the time axis read only two frames per trajectory, not the whole file.
                h.update(ds[i, 0].tobytes())
                h.update(ds[i, -1].tobytes())
            out.append(h.hexdigest())
    return out


def find_duplicate_trajectories(files: Dict[str, Sequence[Path]]) -> Dict[str, Any]:
    """Group trajectories with identical fingerprints across all given files (keys = dataset names)."""
    seen: Dict[str, List[str]] = defaultdict(list)
    n_by_dataset: Dict[str, int] = {}
    for ds, paths in files.items():
        n = 0
        for p in paths:
            for i, fp in enumerate(trajectory_fingerprints(p)):
                seen[fp].append(f"{ds}/{p.name}#{i}")
                n += 1
        n_by_dataset[ds] = n
    groups = [ids for ids in seen.values() if len(ids) > 1]
    return {"n_trajectories": n_by_dataset, "n_trajectories_total": sum(n_by_dataset.values()),
            "n_duplicate_groups": len(groups), "duplicate_groups": groups}


def run_data_integrity(data_dir: Path, results_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Check every allow-listed study and replication file for duplicate trajectories; save the JSON."""
    # An empty replication allow-list resolves to [], so every dataset contributes study + replication files.
    files = {ds: resolve_dataset_files(ds, data_dir, "study") + resolve_dataset_files(ds, data_dir, "replication")
             for ds in CURATED_WELL_DATASETS}
    res = find_duplicate_trajectories(files)
    res["files"] = {ds: [p.name for p in ps] for ds, ps in files.items()}
    res["method"] = "SHA-256 of the raw bytes of the first and last frame of every field, per trajectory"
    res["shear_flow_card_warning"] = (
        "The Hugging Face shear_flow copy is v1.0; its card says about 80% of validation and test trajectories "
        "are exact copies of training trajectories (https://huggingface.co/datasets/polymathic-ai/shear_flow). "
        "Test-vs-train overlap is NOT tested here because the training split is not on disk."
    )
    logger.info("Duplicate-trajectory check: %d trajectories, %d duplicate groups (%s)",
                res["n_trajectories_total"], res["n_duplicate_groups"], res["n_trajectories"])
    (results_dir / "data_integrity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
