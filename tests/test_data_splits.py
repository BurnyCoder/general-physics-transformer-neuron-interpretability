"""Unit tests verifying zero trajectory leakage across Discovery/Val/Test splits and HDF5 loading."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import yaml

from gphyt_interp.data_loader import WellPhysicsSplitDataset, partition_trajectories


def test_partition_trajectories_is_disjoint_complete_and_deterministic() -> None:
    """Discovery, val, and test trajectory indices must be mutually exclusive and exhaustive."""
    s1 = partition_trajectories(20, ratios=(0.5, 0.2, 0.3), seed=42)
    s2 = partition_trajectories(20, ratios=(0.5, 0.2, 0.3), seed=42)
    assert s1 == s2

    set_d, set_v, set_t = set(s1["discovery"]), set(s1["val"]), set(s1["test"])
    assert set_d.isdisjoint(set_v)
    assert set_d.isdisjoint(set_t)
    assert set_v.isdisjoint(set_t)
    assert (set_d | set_v | set_t) == set(range(20))


def test_well_hdf5_loader_maps_buoyancy_resizes_and_prevents_leakage(tmp_path: Path) -> None:
    """Verify HDF5 loader maps `buoyancy` -> ch1, resizes spatial grid, and keeps splits disjoint."""
    h5_path = tmp_path / "rb_mock.hdf5"
    stats_path = tmp_path / "stats.yaml"
    rng = np.random.default_rng(0)

    # Create mock Rayleigh-Benard HDF5 with 10 trajectories, 12 steps, native 64x32 grid.
    with h5py.File(h5_path, "w") as f:
        t0 = f.create_group("t0_fields")
        t1 = f.create_group("t1_fields")
        t0.create_dataset("pressure", data=rng.standard_normal((10, 12, 64, 32)).astype(np.float32))
        t0.create_dataset("buoyancy", data=(2.0 + rng.standard_normal((10, 12, 64, 32))).astype(np.float32))
        t1.create_dataset("velocity", data=rng.standard_normal((10, 12, 64, 32, 2)).astype(np.float32))

    stats_path.write_text(
        yaml.safe_dump(
            {
                "mean": {"pressure": 0.0, "buoyancy": 2.0, "velocity": [0.0, 0.0]},
                "std": {"pressure": 1.0, "buoyancy": 1.0, "velocity": [1.0, 1.0]},
            }
        ),
        encoding="utf-8",
    )

    ds_disc = WellPhysicsSplitDataset("rayleigh_benard", [h5_path], split="discovery", target_hw=(32, 16), normalization="instance")
    ds_val = WellPhysicsSplitDataset("rayleigh_benard", [h5_path], split="val", target_hw=(32, 16), normalization="instance")
    ds_test = WellPhysicsSplitDataset("rayleigh_benard", [h5_path], split="test", target_hw=(32, 16), normalization="zscore", stats_path=stats_path)

    # Zero trajectory overlap between all three splits!
    assert set(ds_disc.trajectory_ids).isdisjoint(ds_val.trajectory_ids)
    assert set(ds_disc.trajectory_ids).isdisjoint(ds_test.trajectory_ids)
    assert set(ds_val.trajectory_ids).isdisjoint(ds_test.trajectory_ids)

    win = ds_test[0]
    assert win.x.shape == (4, 32, 16, 5)
    assert win.y.shape == (1, 32, 16, 5)
    # Channel 2 (temperature) is absent in rayleigh_benard -> strictly 0.
    assert float(win.x[..., 2].abs().max().item()) == 0.0
    # Channel 1 (buoyancy -> density) must be populated and non-zero.
    assert float(win.x[..., 1].abs().max().item()) > 0.1


def test_well_hdf5_loader_converts_euler_momentum_to_velocity(tmp_path: Path) -> None:
    """Verify Euler HDF5 files with `t1_fields/momentum` recover velocity `momentum / density` cleanly."""
    h5_path = tmp_path / "euler_mock.hdf5"
    stats_path = tmp_path / "stats.yaml"
    with h5py.File(h5_path, "w") as f:
        t0 = f.create_group("t0_fields")
        t1 = f.create_group("t1_fields")
        rho = np.full((6, 8, 32, 16), 2.0, dtype=np.float32)
        mom = np.zeros((6, 8, 32, 16, 2), dtype=np.float32)
        mom[..., 0] = 6.0  # u_x = 6 / 2 = 3.0
        mom[..., 1] = -4.0  # u_y = -4 / 2 = -2.0
        t0.create_dataset("pressure", data=np.ones((6, 8, 32, 16), dtype=np.float32))
        t0.create_dataset("density", data=rho)
        t1.create_dataset("momentum", data=mom)

    stats_path.write_text(
        yaml.safe_dump(
            {
                "mean": {"pressure": 0.0, "density": 2.0, "momentum": [0.0, 0.0]},
                "std": {"pressure": 1.0, "density": 1.0, "momentum": [2.0, 2.0]},
            }
        ),
        encoding="utf-8",
    )
    ds = WellPhysicsSplitDataset(
        "euler_multi_quadrants_openBC",
        [h5_path],
        split="all",
        target_hw=(32, 16),
        normalization="zscore",
        stats_path=stats_path,
    )
    win = ds[0]
    # std_vel = std_mom / mean_rho = 2.0 / 2.0 = 1.0 -> normalized u_x == 3.0, u_y == -2.0!
    assert np.isclose(float(win.x[..., 3].mean().item()), 3.0, atol=1e-4)
    assert np.isclose(float(win.x[..., 4].mean().item()), -2.0, atol=1e-4)
    assert float(win.x[..., 2].abs().max().item()) == 0.0


def test_study_and_replication_file_sets_are_disjoint_and_sorted(tmp_path: Path) -> None:
    """The fresh H6-replication files must never enter the original study's split catalog.

    A new HDF5 file on disk (e.g. a replication file) must not change the study file list, otherwise
    `partition_trajectories` would re-partition every earlier Discovery/Validation/Test split.
    """
    import pytest

    from gphyt_interp.config import CURATED_WELL_DATASETS
    from gphyt_interp.data_loader import dataset_file_names, resolve_dataset_files

    for ds in CURATED_WELL_DATASETS:
        study = set(dataset_file_names(ds, "study"))
        repl = set(dataset_file_names(ds, "replication"))
        assert study.isdisjoint(repl), ds

    # Materialize the RB study files plus one extra (replication) file in a fake data dir.
    ds = "rayleigh_benard"
    for rel in dataset_file_names(ds, "study") + dataset_file_names(ds, "replication")[:1]:
        f = tmp_path / ds / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    got = resolve_dataset_files(ds, tmp_path, "study")
    # Same order as the old `sorted(test_dir.glob("*.hdf5"))` loader restricted to study files.
    assert [p.name for p in got] == [
        "rayleigh_benard_Rayleigh_1e10_Prandtl_1.hdf5",
        "rayleigh_benard_Rayleigh_1e10_Prandtl_10.hdf5",
        "rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5",
    ]
    # A missing replication file raises instead of silently shrinking the set.
    with pytest.raises(FileNotFoundError):
        resolve_dataset_files(ds, tmp_path, "replication")
