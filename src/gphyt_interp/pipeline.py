"""
Top-level abstracted pipeline orchestrating all preregistered GPhyT interpretability phases.

Global context:
    Provides a single readable entry point (`python -m gphyt_interp.pipeline` or
    `scripts/run_pipeline.py`) that dispatches cleanly to modular phases:
      - `run0`: Hardware VRAM probe (locking largest fitting model) + baseline MSE verification
      - `run1`: Main Model 3-pillar interpretability (Sparsity, Census/Subcircuits/Recovery, Steering)
      - `run2`: Cross-scale comparison (`S`, `M`, `L`, `XL`)
      - `run3`: Trained baselines (multi-seed BatchTopK SAEs + Sparse Linear Probes)
      - `run4`: Controlled ablations (zero vs mean, GELU sign, clamp vs add, circuit vs single)
    Every raw output is persisted atomically under `results/` for zero-hand-typed
    artifact generation via `scripts/generate_artifacts.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from gphyt_interp.config import CURATED_WELL_DATASETS, InterpConfig
from gphyt_interp.data_loader import (
    TrajectoryWindow,
    WellPhysicsSplitDataset,
    download_well_dataset_files,
    resolve_dataset_files,
)
from gphyt_interp.logging_utils import setup_run_logger
from gphyt_interp.model_loader import (
    download_gphyt_checkpoint,
    load_gphyt_model,
    probe_variant_vram,
)
from gphyt_interp.sparsity import (
    evaluate_model_on_windows,
)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically with readable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    tmp.replace(path)


def load_curated_splits(
    cfg: InterpConfig,
    datasets: Sequence[str],
    n_steps_output: int = 1,
    dt_stride: int = 1,
    max_windows_per_traj: int = 4,
    normalization: str = "zscore",
    use_existing_only: bool = True,
) -> Dict[str, List[TrajectoryWindow]]:
    """Load trajectory-disjoint Discovery, Validation, and Held-Out Test windows across datasets.

    Local explanation:
        Uses the `file_set="study"` allow-list (exact files of the original study), never a folder glob,
        so files downloaded later (e.g. the H6 replication files) cannot change these splits.
    """
    per_ds: Dict[str, Dict[str, List[TrajectoryWindow]]] = {"discovery": {}, "val": {}, "test": {}}
    for ds_name in datasets:
        try:
            files = resolve_dataset_files(ds_name, cfg.data_dir, file_set="study")
        except FileNotFoundError:
            if use_existing_only:
                raise
            files = download_well_dataset_files(ds_name, cfg.data_dir, file_set="study")
        stats_path = cfg.data_dir / ds_name / "stats.yaml"
        for split in ("discovery", "val", "test"):
            ds = WellPhysicsSplitDataset(
                dataset_name=ds_name,
                hdf5_paths=files,
                split=split,
                split_ratios=cfg.split_ratios,
                seed=cfg.seed,
                n_steps_input=4,
                n_steps_output=n_steps_output,
                dt_stride=dt_stride,
                target_hw=(cfg.img_size[1], cfg.img_size[2]),
                normalization=normalization,
                stats_path=stats_path,
                max_windows_per_traj=max_windows_per_traj,
            )
            per_ds[split][ds_name] = [ds[i] for i in range(len(ds))]

    # Round-robin interleave across datasets so every prefix slice (e.g. [:32]) is balanced across physics domains.
    out: Dict[str, List[TrajectoryWindow]] = {"discovery": [], "val": [], "test": []}
    for split in ("discovery", "val", "test"):
        buckets = [per_ds[split][d] for d in datasets if per_ds[split].get(d)]
        max_len = max((len(b) for b in buckets), default=0)
        for i in range(max_len):
            for b in buckets:
                if i < len(b):
                    out[split].append(b[i])
    return out


def load_ood_all_windows(
    cfg: InterpConfig,
    ood_datasets: Sequence[str],
    n_steps_output: int = 10,
    dt_stride: int = 1,
    max_windows_per_traj: int = 3,
    normalization: str = "zscore",
    file_set: str = "study",
) -> List[TrajectoryWindow]:
    """Load ALL trajectories (split="all") of the allow-listed files of the given datasets.

    Local explanation:
        `file_set="study"` serves the zero-shot OOD dataset (TRL, never in Discovery/Validation of this
        study); `file_set="replication"` serves the fresh RB/SF files of the 2026-12-06 H6 replication.
        Datasets whose file set is empty are skipped.
    """
    wins: List[TrajectoryWindow] = []
    for ds_name in ood_datasets:
        try:
            existing_h5 = resolve_dataset_files(ds_name, cfg.data_dir, file_set=file_set)
        except FileNotFoundError:
            existing_h5 = []
        if not existing_h5:
            continue
        stats_path = cfg.data_dir / ds_name / "stats.yaml"
        ds = WellPhysicsSplitDataset(
            dataset_name=ds_name,
            hdf5_paths=existing_h5,
            split="all",
            seed=cfg.seed,
            n_steps_input=4,
            n_steps_output=n_steps_output,
            dt_stride=dt_stride,
            target_hw=(cfg.img_size[1], cfg.img_size[2]),
            normalization=normalization,
            stats_path=stats_path,
            max_windows_per_traj=max_windows_per_traj,
        )
        for i in range(len(ds)):
            wins.append(ds[i])
    return wins


def run0_vram_and_baseline(
    cfg: InterpConfig,
    variants: Sequence[str] = ("XL", "L", "M", "S"),
    datasets: Sequence[str] = tuple(CURATED_WELL_DATASETS.keys()),
) -> Dict[str, Any]:
    """Run 0: Probe RTX 5070 VRAM fit (largest-first) to lock Main Model, then verify baseline MSE."""
    cfg.ensure_dirs()
    logger = setup_run_logger("run0_probe_baseline", cfg.logs_dir)
    logger.info("Starting Run 0 VRAM probe across variants: %s", list(variants))

    vram_results: Dict[str, Any] = {}
    main_variant: Optional[str] = None
    main_dtype_name = "bfloat16"

    for v in variants:
        logger.info("Downloading/checking checkpoint for GPhyT-%s...", v)
        download_gphyt_checkpoint(v, cfg.ckpt_dir)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        probe = probe_variant_vram(v, cfg, dtype=dtype, rollout_steps=25)
        vram_results[v] = probe
        logger.info("GPhyT-%s probe: %s", v, json.dumps(probe))
        if main_variant is None and probe["fits_all"]:
            main_variant = v
            main_dtype_name = "bfloat16" if dtype == torch.bfloat16 else "float32"
            logger.info("Largest fitting variant found (GPhyT-%s); skipping smaller probes in Run 0.", v)
            break

    if main_variant is None:
        main_variant = "S"
        main_dtype_name = "float32"
        logger.warning("No CUDA variant fit under %.1f GB; falling back to GPhyT-S.", cfg.vram_limit_gb)

    probe_summary = {
        "locked_main_variant": main_variant,
        "locked_main_dtype": main_dtype_name,
        "vram_limit_gb": cfg.vram_limit_gb,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "probes": vram_results,
    }
    save_json(cfg.results_dir / "run0_vram_probe.json", probe_summary)
    logger.info("Locked Main Model: GPhyT-%s (%s)", main_variant, main_dtype_name)

    # Verify baseline MSE across both normalization modes (`instance` vs `zscore`) on each dataset
    # so we lock the exact normalization matching arXiv:2509.13805 Table 2 / Appendix Table 3!
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if main_dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(main_variant, cfg, device=device, dtype=dtype, load_weights=True)

    baseline_per_ds: Dict[str, Any] = {}
    for ds_name in datasets:
        logger.info("Evaluating intact baseline GPhyT-%s on dataset %s...", main_variant, ds_name)
        ds_entry: Dict[str, Any] = {}
        for norm_mode in ("instance", "zscore"):
            splits = load_curated_splits(
                cfg,
                datasets=[ds_name],
                n_steps_output=10,
                dt_stride=1,
                max_windows_per_traj=2,
                normalization=norm_mode,
            )
            test_wins = splits["test"][:24]
            eval_1 = evaluate_model_on_windows(model, test_wins, device, dtype, rollout_steps=1)
            eval_10 = evaluate_model_on_windows(model, test_wins[:8], device, dtype, rollout_steps=10)
            ds_entry[norm_mode] = {
                "step1_mse": eval_1["mse_ci"],
                "step1_nmse": eval_1["nmse_ci"],
                "step1_vrmse": eval_1["vrmse_ci"],
                "rollout10_mse": eval_10["mse_ci"],
                "rollout10_nmse": eval_10["nmse_ci"],
            }
            logger.info(
                "  %s [%s] -> 1-step MSE=%.5f NMSE=%.5f | 10-step MSE=%.5f",
                ds_name,
                norm_mode,
                eval_1["mse_ci"]["mean"],
                eval_1["nmse_ci"]["mean"],
                eval_10["mse_ci"]["mean"],
            )
        baseline_per_ds[ds_name] = ds_entry

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baseline_out = {
        "main_variant": main_variant,
        "dtype": main_dtype_name,
        "per_dataset": baseline_per_ds,
    }
    save_json(cfg.results_dir / "run0_baseline_mse.json", baseline_out)
    return {"vram": probe_summary, "baseline": baseline_out}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for modular execution of preregistered phases."""
    from gphyt_interp.experiments import (
        frozen_shortlist_from_verified,
        run1_clean_main,
        run1_main_interpretability,
        run1_steer_main,
        run2_cross_scale_variant,
        run3_sae_and_probe_baselines,
        run4_ablations,
        run4_recovery_finetune,
    )

    parser = argparse.ArgumentParser(description="GPhyT Native Neuron Interpretability Pipeline")
    parser.add_argument(
        "--phase",
        choices=[
            "run0",
            "run1_steer",
            "run1_clean",
            "run1",
            "run2",
            "run3",
            "run4",
            "run4_ft",
            "steering_sweeps",
            "steering_lab",
            "run5_h6_replicate",
            "audit_reanalysis",
            "audit_controls",
            "data_integrity",
            "run1_consistency",
            "dashboard",
        ],
        required=True,
        help="Pipeline phase to execute (run1_steer runs neuron finding & steering FIRST)",
    )
    parser.add_argument("--variant", type=str, default=None, help="Override GPhyT variant (S, M, L, XL)")
    parser.add_argument("--dtype", type=str, default=None, help="Override precision (bfloat16, float32)")
    parser.add_argument("--norm", type=str, default="zscore", choices=["instance", "zscore"])
    parser.add_argument("--datasets", nargs="+", default=list(CURATED_WELL_DATASETS.keys()))
    parser.add_argument("--max-units", type=int, default=None, help="run5_h6_replicate: only the first N units (timing pilot)")
    parser.add_argument("--skip-exploratory", action="store_true", help="run5_h6_replicate: skip the exploratory M=100 re-run; audit_controls: skip the extra fine-tune seeds")
    parser.add_argument("--results-subdir", type=str, default=None,
                        help="Write this phase's results to results/<subdir>/ (audit re-runs keep the original files intact)")
    parser.add_argument("--frozen-from", type=str, default=None,
                        help="run1_steer: re-verify the frozen shortlist (and its M=100 high-power subset) stored in this "
                             "run1_steering_verified_*.json instead of re-screening; combine with --results-subdir")
    args = parser.parse_args(argv)
    cfg = InterpConfig()
    cfg.ensure_dirs()
    # Read the Run-0 probe (locked variant/dtype) from the top-level results folder BEFORE any redirect below.
    probe_path = cfg.results_dir / "run0_vram_probe.json"
    if args.results_subdir:
        cfg.results_dir = cfg.results_dir / args.results_subdir
        cfg.results_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "run0":
        run0_vram_and_baseline(cfg, datasets=args.datasets)
        return
    if args.phase == "data_integrity":
        # CPU-only duplicate-trajectory check over every allow-listed file (2026-12-07 audit; shear_flow v1.0 card warning).
        from gphyt_interp.data_integrity import run_data_integrity
        from gphyt_interp.logging_utils import setup_run_logger

        run_data_integrity(cfg.data_dir, cfg.results_dir, setup_run_logger("data_integrity", cfg.logs_dir))
        return
    if args.phase == "run1_consistency":
        # CPU-only: original run1_*_<variant>.json vs the clean re-run in results/<subdir>/ (addendum section 3).
        from gphyt_interp.logging_utils import setup_run_logger
        from gphyt_interp.run1_consistency import run_run1_consistency

        top = cfg.results_dir.parent if args.results_subdir else cfg.results_dir
        run_run1_consistency(top, args.results_subdir or "run1_clean_rerun", args.variant or "XL",
                             setup_run_logger("run1_consistency", cfg.logs_dir))
        return
    if args.phase == "dashboard":
        import uvicorn
        from gphyt_interp.dashboard import create_dashboard_app

        app = create_dashboard_app(cfg.logs_dir)
        uvicorn.run(app, host="127.0.0.1", port=cfg.dashboard_port)
        return

    # Load locked Main Model from Run 0 probe unless explicitly overridden.
    if probe_path.exists():
        probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
        variant = args.variant or probe_data["locked_main_variant"]
        dtype_name = args.dtype or probe_data["locked_main_dtype"]
    else:
        variant = args.variant or "M"
        dtype_name = args.dtype or "bfloat16"

    # Enforce strict zero-shot OOD isolation across ALL phases: `ood_physics`
    # (`turbulent_radiative_layer_2D`) NEVER enters Discovery, Validation, PCA, or SAE training!
    id_ds = [d for d in args.datasets if CURATED_WELL_DATASETS[d]["regime"] == "in_distribution"]
    split_ds = [d for d in args.datasets if CURATED_WELL_DATASETS[d]["regime"] != "ood_physics"]
    ood_phys_ds = [d for d in args.datasets if CURATED_WELL_DATASETS[d]["regime"] == "ood_physics"]
    ood_all_ds = [d for d in args.datasets if CURATED_WELL_DATASETS[d]["regime"] != "in_distribution"]

    if args.phase == "audit_reanalysis":
        # Offline literal-preregistration re-analysis of stored results (reports/preregistration-addendum-2026-12-06.md §1).
        from gphyt_interp.audit_reanalysis import run_audit_reanalysis
        from gphyt_interp.logging_utils import setup_run_logger

        run_audit_reanalysis(cfg.results_dir, variant=args.variant or "XL", logger=setup_run_logger("audit_reanalysis", cfg.logs_dir))
        return

    if args.phase == "audit_controls":
        from gphyt_interp.audit_controls import run_audit_controls_main

        run_audit_controls_main(cfg, variant, dtype_name, args.norm, split_datasets=split_ds, skip_finetune=args.skip_exploratory)
        return

    if args.phase == "run5_h6_replicate":
        # Confirmatory H6 replication on fresh trajectories (reports/preregistration-addendum-2026-12-06.md §2).
        from gphyt_interp.h6_replication import run5_h6_replicate_main

        run5_h6_replicate_main(cfg, variant, dtype_name, args.norm, max_units=args.max_units, skip_exploratory=args.skip_exploratory)
        return

    if args.phase in ("run1_steer", "run1"):
        # Strict zero-shot OOD guarantee: Discovery & Validation come EXCLUSIVELY from In-Distribution
        # trajectories (`rayleigh_benard`, `shear_flow`); OOD physics (`turbulent_radiative_layer_2D`)
        # and OOD boundary (`euler_multi_quadrants_openBC`) are evaluated zero-shot!
        splits = load_curated_splits(cfg, datasets=id_ds or args.datasets, n_steps_output=1, max_windows_per_traj=4, normalization=args.norm)
        roll_splits = load_curated_splits(cfg, datasets=id_ds or args.datasets, n_steps_output=15, max_windows_per_traj=1, normalization=args.norm)
        ood_test_wins = load_ood_all_windows(cfg, ood_all_ds, n_steps_output=10, max_windows_per_traj=2, normalization=args.norm) if ood_all_ds else []
        if args.phase == "run1_steer":
            # Optional exact re-verification of the published frozen shortlist (audit 2026-12-06 plan, Step 2).
            frozen, hp, n_hp = frozen_shortlist_from_verified(Path(args.frozen_from)) if args.frozen_from else (None, None, 100)
            run1_steer_main(
                cfg=cfg,
                variant=variant,
                dtype_name=dtype_name,
                splits=splits,
                rollout_test_windows=roll_splits["test"],
                ood_test_windows=ood_test_wins,
                frozen_shortlist=frozen,
                high_power_neurons=hp,
                high_power_controls=n_hp,
            )
        else:
            run1_main_interpretability(
                cfg=cfg,
                variant=variant,
                dtype_name=dtype_name,
                splits=splits,
                rollout_test_windows=roll_splits["test"],
                ood_test_windows=ood_test_wins,
            )
    elif args.phase == "run1_clean":
        splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=3, normalization=args.norm)
        roll_splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=15, max_windows_per_traj=1, normalization=args.norm)
        ood_test_wins = load_ood_all_windows(cfg, ood_phys_ds, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm) if ood_phys_ds else []
        ood_roll_wins = load_ood_all_windows(cfg, ood_phys_ds, n_steps_output=15, max_windows_per_traj=1, normalization=args.norm) if ood_phys_ds else []
        run1_clean_main(
            cfg=cfg,
            variant=variant,
            dtype_name=dtype_name,
            splits=splits,
            rollout_test_windows=roll_splits["test"] + ood_roll_wins,
            ood_test_windows=ood_test_wins,
        )
    elif args.phase == "run2":
        splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm)
        ood_test_wins = load_ood_all_windows(cfg, ood_phys_ds, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm) if ood_phys_ds else []
        variants_to_run = [args.variant] if args.variant else ["S", "M", "L", "XL"]
        for v_run in variants_to_run:
            v_dtype = args.dtype or ("float32" if v_run == "S" else dtype_name)
            run2_cross_scale_variant(
                cfg, variant=v_run, dtype_name=v_dtype, splits=splits, ood_test_windows=ood_test_wins
            )
    elif args.phase == "run3":
        splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=4, normalization=args.norm)
        ood_test_wins = load_ood_all_windows(cfg, ood_phys_ds, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm) if ood_phys_ds else []
        run3_sae_and_probe_baselines(
            cfg, variant=variant, dtype_name=dtype_name, splits=splits, ood_test_windows=ood_test_wins
        )
    elif args.phase == "run4":
        splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm)
        ood_test_wins = load_ood_all_windows(cfg, ood_phys_ds, n_steps_output=1, max_windows_per_traj=2, normalization=args.norm) if ood_phys_ds else []
        steer_path = cfg.results_dir / f"run1_steering_verified_{variant}.json"
        top_steered = json.loads(steer_path.read_text(encoding="utf-8")).get("verified_neurons", []) if steer_path.exists() else []
        run4_ablations(
            cfg, variant=variant, dtype_name=dtype_name, splits=splits, top_steered=top_steered, ood_test_windows=ood_test_wins
        )
        ft_splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=3, normalization=args.norm)
        ft_roll = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=10, max_windows_per_traj=1, normalization=args.norm)
        run4_recovery_finetune(
            cfg, variant="S", dtype_name="float32", splits=ft_splits, rollout_test_windows=ft_roll["test"]
        )
    elif args.phase == "run4_ft":
        ft_variant = args.variant or "S"
        ft_dtype = args.dtype or ("float32" if ft_variant == "S" else dtype_name)
        ft_splits = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=1, max_windows_per_traj=3, normalization=args.norm)
        ft_roll = load_curated_splits(cfg, datasets=split_ds or args.datasets, n_steps_output=10, max_windows_per_traj=1, normalization=args.norm)
        run4_recovery_finetune(
            cfg, variant=ft_variant, dtype_name=ft_dtype, splits=ft_splits, rollout_test_windows=ft_roll["test"]
        )
    elif args.phase == "steering_sweeps":
        from gphyt_interp.steering_viz_data import run_featured_steering_sweeps

        run_featured_steering_sweeps(cfg, variant=variant, dtype_name=dtype_name)
    elif args.phase == "steering_lab":
        import uvicorn
        from gphyt_interp.steering_server import create_live_steering_app_from_config

        app = create_live_steering_app_from_config(cfg, variant=variant, dtype_name=dtype_name)
        uvicorn.run(app, host="127.0.0.1", port=cfg.dashboard_port)


if __name__ == "__main__":
    main()
