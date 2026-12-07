"""Unit test: the duplicate-trajectory check finds a copied trajectory across files and nothing else."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from gphyt_interp.data_integrity import find_duplicate_trajectories


def _write_well_file(path: Path, pressure: np.ndarray, velocity: np.ndarray) -> None:
    """Minimal Well-layout HDF5: t0_fields/pressure (n, t, x, y) and t1_fields/velocity (n, t, x, y, 2)."""
    with h5py.File(path, "w") as f:
        f.create_group("t0_fields").create_dataset("pressure", data=pressure)
        f.create_group("t1_fields").create_dataset("velocity", data=velocity)


def test_duplicate_trajectory_is_found_across_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    p = rng.standard_normal((3, 5, 8, 4)).astype(np.float32)
    v = rng.standard_normal((3, 5, 8, 4, 2)).astype(np.float32)
    _write_well_file(tmp_path / "a.hdf5", p, v)
    # File b copies trajectory 1 of file a (an "exact copy": same initial condition, same evolution)
    # and adds one trajectory that matches a's trajectory 2 at t=0 but evolves differently.
    p_b, v_b = p[[1, 2]].copy(), v[[1, 2]].copy()
    p_b[1, -1] += 1.0
    _write_well_file(tmp_path / "b.hdf5", p_b, v_b)

    res = find_duplicate_trajectories({"ds": [tmp_path / "a.hdf5", tmp_path / "b.hdf5"]})

    assert res["n_trajectories_total"] == 5
    assert res["n_duplicate_groups"] == 1
    assert sorted(res["duplicate_groups"][0]) == ["ds/a.hdf5#1", "ds/b.hdf5#0"]
