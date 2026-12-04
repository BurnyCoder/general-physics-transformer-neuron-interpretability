"""
Modular experiment runners for Runs 1 through 4 (Main, Cross-Scale, SAEs/Probes, Ablations).

Global context:
    Keeps `pipeline.py` clean and abstracted by encapsulating each preregistered
    experimental run (R1.1-R4.2 from `reports/planned-runs.md`) as a resumable
    phase that persists raw JSON/NPZ outputs strictly under `results/` and emits
    real-time telemetry to `LiveMetricsWriter`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from gphyt_interp.census import compute_direct_field_lens, run_neuron_census
from gphyt_interp.config import MODEL_VARIANTS, InterpConfig
from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.eval_descriptions import evaluate_rules_detection_and_recovery
from gphyt_interp.hooks import get_mlp_modules, temporary_hooks
from gphyt_interp.logging_utils import LiveMetricsWriter, setup_run_logger
from gphyt_interp.model_loader import load_gphyt_model
from gphyt_interp.observables import (
    OBSERVABLE_NAMES,
    STEERING_TARGET_OBSERVABLES,
    compute_patch_observables,
)
from gphyt_interp.sae_baseline import (
    evaluate_sae_goodfire_audit,
    evaluate_sae_vs_native_head_to_head,
    run_sparse_linear_probes,
    train_batchtopk_sae,
)
from gphyt_interp.sparsity import (
    evaluate_model_on_windows,
    run_cayley_rotational_recovery,
    run_sparsity_and_privileged_basis_suite,
)
from gphyt_interp.stats import holm_bonferroni
from gphyt_interp.steering import (
    quick_val_score_candidate,
    run_synthetic_pde_counterfactual_probes,
    screen_steering_candidates_gradient,
    validate_steered_neuron,
)
from gphyt_interp.subcircuits import analyze_subcircuits_and_modes


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    tmp.replace(path)


def _select_representative_layers(num_layers: int) -> List[int]:
    """Select early (~20%), middle (~50%), and late (~85%) layer indices for deep analyses."""
    return sorted({max(0, int(round(num_layers * f))) for f in (0.18, 0.50, 0.85) if int(round(num_layers * f)) < num_layers})


def _collect_layer_activations_and_obs(
    model: nn.Module,
    windows: Sequence[TrajectoryWindow],
    layer: int,
    device: torch.device,
    dtype: torch.dtype,
    patch_size: Tuple[int, int, int] = (1, 16, 16),
    max_tokens: int = 16384,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Harvest flattened post-GELU activations `(N, d_mlp)` and aligned 25-observable vectors `(N, 25)`."""
    d_mlp = model.attention_blocks[layer].mlp.mlp[0].out_features
    acts_list: List[torch.Tensor] = []
    obs_list: List[np.ndarray] = []
    total = 0
    with torch.inference_mode():
        for w in windows:
            x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
            with temporary_hooks(model) as hm:
                c = hm.record_mlp_activations(layers=[layer], to_cpu=True)
                _ = model(x)
            a_flat = c["post"][layer].reshape(-1, d_mlp).float()
            o_flat = compute_patch_observables(w.x.unsqueeze(0), patch_size=patch_size).reshape(-1, len(OBSERVABLE_NAMES)).numpy()
            acts_list.append(a_flat)
            obs_list.append(o_flat)
            total += a_flat.shape[0]
            if total >= max_tokens:
                break
    acts = torch.cat(acts_list, dim=0)[:max_tokens]
    obs = np.concatenate(obs_list, axis=0)[:max_tokens]
    return acts, obs


def run1_steer_main(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    rollout_test_windows: Sequence[TrajectoryWindow],
    ood_test_windows: Sequence[TrajectoryWindow],
    n_steering_controls: int = 30,
) -> Dict[str, Any]:
    """Experiment 1A (FIRST EXPERIMENT): Discover & causally validate steerable native physics neurons.

    Global context:
        Runs immediately after Run 0 locks our largest fitting model so we find
        and rigorously validate steerable native neurons (across 11 physical
        observables, with M=30 norm-matched controls, localized 2x2 patch
        steering, counterfactual activation patching, 10-step rollouts, and
        zero-shot OOD transfer) before the longer sparsity/census/SAE sweeps.
    """
    logger = setup_run_logger(f"run1_steer_{variant}", cfg.logs_dir)
    live = LiveMetricsWriter(cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32

    logger.info("Loading Main Model GPhyT-%s (%s) on %s for Experiment 1A (Neuron Finding & Steering)", variant, dtype_name, device)
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    all_layers = list(range(num_layers))
    disc_wins = splits["discovery"]
    val_wins = splits["val"]
    test_wins = splits["test"]

    # ---- Step 1: Gradient-Attribution Causal Screening across ALL layers & 11 physical observables ----
    logger.info("R1.6: Running gradient causal screening on Discovery windows across all %d layers...", num_layers)
    screen_res = screen_steering_candidates_gradient(
        model=model,
        discovery_windows=disc_wins[:16],
        layers=all_layers,
        device=device,
        dtype=dtype,
        target_observables=STEERING_TARGET_OBSERVABLES,
        top_k_per_observable=6,
    )
    _save_json(
        cfg.results_dir / f"run1_steering_screen_{variant}.json",
        {
            "variant": variant,
            "n_discovery_windows": screen_res["n_discovery_windows"],
            "candidates_by_observable": screen_res["candidates_by_observable"],
        },
    )

    # ---- Step 2: Fast Validation-split shortlisting (zero test peeking!) ----
    # Pick top 1 overall + top 1 deep-interior (L4..L-5) distinct neuron per observable on Validation.
    logger.info("R1.6b: Freezing steering shortlist on Validation split (%d val windows)...", len(val_wins))
    shortlist: List[Dict[str, Any]] = []
    used_neurons = set()
    for oi, (obs_name, cand_list) in enumerate(screen_res["candidates_by_observable"].items()):
        val_scored = []
        for cand in cand_list[:8]:
            ln = (cand["layer"], cand["neuron"])
            if ln in used_neurons:
                continue
            qv = quick_val_score_candidate(
                model=model,
                val_windows=val_wins[:8],
                layer=cand["layer"],
                neuron_idx=cand["neuron"],
                neuron_std=cand["neuron_std"],
                target_observable=obs_name,
                device=device,
                dtype=dtype,
                operating_alpha=2.0,
                n_controls=4,
                seed=cfg.seed,
            )
            val_scored.append((qv["score"], cand))
        val_scored.sort(key=lambda t: t[0], reverse=True)
        # Always include top overall neuron AND (if distinct) top deep-interior circuit neuron (4 <= L <= num_layers-5).
        chosen = []
        if val_scored:
            chosen.append(val_scored[0][1])
            for _, c in val_scored[1:]:
                if 4 <= c["layer"] <= num_layers - 5 and (c["layer"], c["neuron"]) != (chosen[0]["layer"], chosen[0]["neuron"]):
                    chosen.append(c)
                    break
        for best_c in chosen:
            shortlist.append(best_c)
            used_neurons.add((best_c["layer"], best_c["neuron"]))
        logger.info(
            "  Val [%d/%d] %-17s -> froze %s",
            oi + 1,
            len(screen_res["candidates_by_observable"]),
            obs_name,
            ", ".join(f"L{c['layer']} N{c['neuron']}" for c in chosen),
        )

    # ---- Step 3: Full Preregistered H6 Causal Steering Validation on Held-Out Test & Zero-Shot OOD ----
    logger.info("R1.7: Running full H6 causal steering validation on %d frozen candidates...", len(shortlist))
    verified_list: List[Dict[str, Any]] = []
    raw_p_neurons: List[float] = []
    raw_p_dirs: List[float] = []

    for ci, cand in enumerate(shortlist):
        logger.info(
            "  [%d/%d] Validating L%d N%d -> %s",
            ci + 1,
            len(shortlist),
            cand["layer"],
            cand["neuron"],
            cand["observable"],
        )
        res_id = validate_steered_neuron(
            model=model,
            test_windows=test_wins[:16],
            layer=cand["layer"],
            neuron_idx=cand["neuron"],
            neuron_std=cand["neuron_std"],
            neuron_mean=cand["neuron_mean"],
            target_observable=cand["observable"],
            device=device,
            dtype=dtype,
            alphas=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            operating_alpha=2.0,
            n_random_controls=n_steering_controls,
            rollout_steps=10,
            seed=cfg.seed,
        )
        res_ood = None
        if ood_test_windows:
            res_ood = validate_steered_neuron(
                model=model,
                test_windows=ood_test_windows[:12],
                layer=cand["layer"],
                neuron_idx=cand["neuron"],
                neuron_std=cand["neuron_std"],
                neuron_mean=cand["neuron_mean"],
                target_observable=cand["observable"],
                device=device,
                dtype=dtype,
                alphas=(-2.0, 0.0, 2.0),
                operating_alpha=2.0,
                n_random_controls=15,
                rollout_steps=10,
                seed=cfg.seed + 55,
            )

        lens_l = compute_direct_field_lens(model, cand["layer"])
        neuron_stamp = lens_l[cand["neuron"]].numpy().tolist()

        entry = {
            **res_id,
            "ood_transfer": res_ood,
            "direct_field_lens_l2": float(lens_l[cand["neuron"]].norm().item()),
            "screening_composite": cand["composite_score"],
        }
        verified_list.append(entry)
        raw_p_neurons.append(res_id["vs_random_neurons"]["p_value"])
        raw_p_dirs.append(res_id["vs_random_directions"]["p_value"])
        logger.info(
            "    -> rho=%+.2f | z_rn=%+.2f z_rd=%+.2f | loc=%.1f%% (%.1fx) | OOD_z=%s | H6_local=%s H6_bcast=%s",
            res_id["monotonicity_spearman_rho"],
            res_id["vs_random_neurons"]["z_score"],
            res_id["vs_random_directions"]["z_score"],
            100.0 * res_id["localized_patch_energy_frac"],
            res_id["spatial_enrichment"],
            f"{res_ood['vs_random_neurons']['z_score']:+.2f}" if res_ood else "n/a",
            res_id["criteria"]["passes_all_h6"],
            res_id["criteria"]["passes_h6_broadcast"],
        )
        # Atomic incremental checkpoint so progress is preserved after every neuron.
        _save_json(
            cfg.results_dir / f"run1_steering_verified_{variant}.json",
            {
                "variant": variant,
                "n_shortlisted": len(shortlist),
                "n_completed": len(verified_list),
                "n_passing_all_h6": sum(1 for r in verified_list if r["criteria"]["passes_all_h6"]),
                "n_passing_h6_broadcast": sum(
                    1 for r in verified_list if r["criteria"]["passes_h6_broadcast"] and not r["criteria"]["passes_all_h6"]
                ),
                "verified_neurons": verified_list,
            },
        )
        live.emit(
            "R1_steer",
            ci + 1,
            {
                "layer": cand["layer"],
                "neuron": cand["neuron"],
                "observable": cand["observable"],
                "z_vs_rand": res_id["vs_random_neurons"]["z_score"],
                "passes_h6": res_id["criteria"]["passes_all_h6"],
            },
        )
        if res_id["criteria"]["passes_all_h6"] or res_id["criteria"]["passes_h6_broadcast"] or ci < 6:
            _save_steering_rollout_artifact(
                model=model,
                win=rollout_test_windows[0] if rollout_test_windows else test_wins[0],
                layer=cand["layer"],
                neuron_idx=cand["neuron"],
                neuron_std=cand["neuron_std"],
                target_observable=cand["observable"],
                lens_stamp=np.asarray(neuron_stamp, dtype=np.float32),
                out_path=cfg.results_dir / f"rollout_L{cand['layer']}_N{cand['neuron']}_{cand['observable']}.npz",
                device=device,
                dtype=dtype,
                rollout_steps=min(15, rollout_test_windows[0].y.shape[0] if rollout_test_windows else 1),
            )

    adj_n = holm_bonferroni(raw_p_neurons)
    adj_d = holm_bonferroni(raw_p_dirs)
    adj_nt = holm_bonferroni([r["vs_random_neurons"]["p_value_t"] for r in verified_list])
    adj_dt = holm_bonferroni([r["vs_random_directions"]["p_value_t"] for r in verified_list])
    for row, pn, pd, pnt, pdt in zip(verified_list, adj_n, adj_d, adj_nt, adj_dt):
        row["vs_random_neurons"]["p_adj_holm"] = pn
        row["vs_random_directions"]["p_adj_holm"] = pd
        row["vs_random_neurons"]["p_t_adj_holm"] = pnt
        row["vs_random_directions"]["p_t_adj_holm"] = pdt
        # Enforce Holm-Bonferroni corrected Student-t < 0.001 on C2 as well!
        row["criteria"]["c2_vs_controls"] = bool(
            row["criteria"]["c2_vs_controls"] and pnt < 0.001 and pdt < 0.001
        )
        c = row["criteria"]
        c["passes_all_h6"] = bool(
            c["c1_monotonic"]
            and c["c2_vs_controls"]
            and c["c3_spec_and_rollout"]
            and c["c4_spatial_locality"]
            and c["c5_necessity_or_patch"]
        )
        c["passes_h6_broadcast"] = bool(
            c["c1_monotonic"]
            and c["c2_vs_controls"]
            and c["c3_spec_and_rollout"]
            and c["c5_necessity_or_patch"]
            and row["spatial_enrichment"] >= 2.0
        )

    # ---- Step 4: Controlled Analytical PDE Counterfactual Probes on Top Verified Neurons ----
    top_for_synth = [
        r for r in verified_list if r["criteria"]["passes_all_h6"] or r["criteria"]["passes_h6_broadcast"]
    ]
    if not top_for_synth:
        top_for_synth = sorted(
            verified_list, key=lambda r: abs(r["vs_random_neurons"]["z_score"]), reverse=True
        )[:6]
    logger.info("R1.7b: Running controlled analytical PDE probes on %d top verified neurons...", len(top_for_synth))
    synth_probes = run_synthetic_pde_counterfactual_probes(
        model=model,
        verified_neurons=top_for_synth,
        device=device,
        dtype=dtype,
    )
    _save_json(cfg.results_dir / f"run1_synthetic_pde_probes_{variant}.json", synth_probes)

    n_passing = sum(1 for r in verified_list if r["criteria"]["passes_all_h6"])
    n_broadcast = sum(
        1 for r in verified_list if r["criteria"]["passes_h6_broadcast"] and not r["criteria"]["passes_all_h6"]
    )
    steering_summary = {
        "variant": variant,
        "n_shortlisted": len(verified_list),
        "n_passing_all_h6": n_passing,
        "n_passing_h6_broadcast": n_broadcast,
        "n_id_discovery_windows": len(disc_wins),
        "n_id_val_windows": len(val_wins),
        "n_id_test_windows": len(test_wins),
        "n_ood_test_windows": len(ood_test_windows),
        "verified_neurons": verified_list,
    }
    _save_json(cfg.results_dir / f"run1_steering_verified_{variant}.json", steering_summary)
    logger.info(
        "Experiment 1A complete: %d strict H6 local knobs + %d deep-circuit broadcast knobs (out of %d frozen candidates)!",
        n_passing,
        n_broadcast,
        len(verified_list),
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return steering_summary


def run1_clean_main(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    rollout_test_windows: Sequence[TrajectoryWindow],
) -> Dict[str, Any]:
    """Experiment 1B: Goodfire Already-Clean pillars (Sparsity, Rotation, Census, Subcircuits, Recovery)."""
    logger = setup_run_logger(f"run1_clean_{variant}", cfg.logs_dir)
    live = LiveMetricsWriter(cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32

    logger.info("Loading Main Model GPhyT-%s (%s) on %s for Experiment 1B (Already-Clean Pillars)", variant, dtype_name, device)
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    all_layers = list(range(num_layers))
    rep_layers = _select_representative_layers(num_layers)
    disc_wins = splits["discovery"]
    test_wins = splits["test"]

    # ---- R1.1: Pillar 1 Functional Sparsity & Privileged-Basis Suite (1-step & 10-step rollout) ----
    logger.info("R1.1: Running 1-step & 10-step sparsity sweeps across %d layers...", num_layers)
    sparsity_1step = run_sparsity_and_privileged_basis_suite(
        model=model,
        discovery_windows=disc_wins[:32],
        test_windows=test_wins[:32],
        layers=all_layers,
        device=device,
        dtype=dtype,
        k_fractions=(0.01, 0.02, 0.05, 0.08, 0.10, 0.20, 0.50),
        orth_seeds=(101, 202, 303),
        rollout_steps=1,
        include_pca=True,
        use_mean_baseline=True,
    )
    sparsity_10step = run_sparsity_and_privileged_basis_suite(
        model=model,
        discovery_windows=disc_wins[:24],
        test_windows=rollout_test_windows[:12],
        layers=all_layers,
        device=device,
        dtype=dtype,
        k_fractions=(0.05, 0.10, 0.20, 0.50),
        orth_seeds=(101, 202, 303),
        rollout_steps=10,
        include_pca=False,
        use_mean_baseline=True,
    )
    _save_json(
        cfg.results_dir / f"run1_sparsity_{variant}.json",
        {"variant": variant, "dtype": dtype_name, "step1": sparsity_1step, "rollout10": sparsity_10step},
    )
    live.emit("R1.1_sparsity", 1, {"variant": variant, "intact_nmse": sparsity_1step["intact"]["nmse_ci"]["mean"]})
    logger.info("R1.1 complete -> saved run1_sparsity_%s.json", variant)

    # ---- R1.2: Cayley Rotational Kurtosis Recovery across early/mid/late layers ----
    logger.info("R1.2: Running Cayley rotational recovery on representative layers %s...", rep_layers)
    rot_results: Dict[str, Any] = {}
    for l in rep_layers:
        acts_l, _ = _collect_layer_activations_and_obs(model, disc_wins[:24], l, device, dtype, max_tokens=4096)
        rot_l = run_cayley_rotational_recovery(acts_l, subspace_dim=128, steps=350, lr=0.05, seeds=(0, 1, 2), device=device)
        rot_results[f"L{l}"] = rot_l
        logger.info(
            "  Layer %d rotational recovery: mean_cos=%.4f (null=%.4f, p=%.4f)",
            l,
            rot_l["mean_hungarian_cos"],
            rot_l["null_mean_cos"],
            rot_l["p_value_vs_null"],
        )
    _save_json(cfg.results_dir / f"run1_rotation_{variant}.json", {"variant": variant, "layers": rot_results})

    # ---- R1.3: Full-Model Neuron Census + Direct Field Lens ----
    logger.info("R1.3: Running full-model neuron census across all %d layers...", num_layers)
    census_res = run_neuron_census(
        model=model,
        windows=disc_wins[:40],
        layers=all_layers,
        device=device,
        dtype=dtype,
        patch_size=cfg.patch_size,
    )
    census_arrays = census_res.pop("arrays")
    np.savez_compressed(cfg.results_dir / f"run1_census_{variant}.npz", **census_arrays)
    _save_json(cfg.results_dir / f"run1_census_{variant}.json", {"variant": variant, **census_res})
    logger.info(
        "R1.3 complete: native max|r|=%.4f vs random=%.4f (p=%.4g)",
        census_res["overall_native_corr_ci"]["mean"],
        census_res["overall_random_corr_ci"]["mean"],
        census_res["overall_selectivity_stat"]["p_value"],
    )

    # ---- R1.4 & R1.5: Stratified Subcircuits/Modes + Held-Out Detection AUROC & Recovery Score ----
    logger.info("R1.4/R1.5: Analyzing subcircuits, Leiden modes, detection AUROC & ablation recovery...")
    subcircuit_out: Dict[str, Any] = {}
    recovery_out: Dict[str, Any] = {}
    rng = np.random.default_rng(cfg.seed)
    for l in rep_layers:
        d_mlp = model.attention_blocks[l].mlp.mlp[0].out_features
        corrs_l = census_arrays[f"L{l}_native_max_abs_corr"]
        top20 = np.argsort(corrs_l)[-20:][::-1].tolist()
        rem = [i for i in range(d_mlp) if i not in set(top20)]
        rand20 = rng.choice(rem, size=min(20, len(rem)), replace=False).tolist()
        strat_neurons = top20 + rand20

        sub_l = analyze_subcircuits_and_modes(
            model=model,
            windows=disc_wins[:24],
            target_layer=l,
            neuron_indices=strat_neurons,
            device=device,
            dtype=dtype,
            n_firings_per_unit=28,
            seed=cfg.seed,
        )
        subcircuit_out[f"L{l}"] = sub_l

        rec_l = evaluate_rules_detection_and_recovery(
            model=model,
            discovery_windows=disc_wins[:24],
            test_windows=test_wins[:24],
            layer=l,
            neuron_indices=strat_neurons,
            device=device,
            dtype=dtype,
            patch_size=cfg.patch_size,
            seed=cfg.seed,
        )
        recovery_out[f"L{l}"] = rec_l
        logger.info(
            "  Layer %d: modes=%.2f vs rnd=%.2f | AUROC=%.3f vs rnd=%.3f | Recovery=%.3f vs rnd=%.3f",
            l,
            sub_l["summary"]["native_modes_mean"]["mean"],
            sub_l["summary"]["random_modes_mean"]["mean"],
            rec_l["summary"]["native_auroc_ci"]["mean"],
            rec_l["summary"]["random_auroc_ci"]["mean"],
            rec_l["summary"]["native_recovery_ci"]["mean"],
            rec_l["summary"]["random_recovery_ci"]["mean"],
        )
    _save_json(cfg.results_dir / f"run1_subcircuits_{variant}.json", {"variant": variant, "layers": subcircuit_out})
    _save_json(cfg.results_dir / f"run1_eval_recovery_{variant}.json", {"variant": variant, "layers": recovery_out})

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "sparsity": sparsity_1step,
        "rotation": rot_results,
        "census": census_res,
        "subcircuits": subcircuit_out,
        "recovery": recovery_out,
    }


def run1_main_interpretability(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    rollout_test_windows: Sequence[TrajectoryWindow],
    ood_test_windows: Sequence[TrajectoryWindow],
    n_steering_controls: int = 30,
) -> Dict[str, Any]:
    """Run Experiment 1A (Neuron Finding & Steering FIRST) followed by Experiment 1B (Already-Clean Pillars)."""
    steering = run1_steer_main(
        cfg=cfg,
        variant=variant,
        dtype_name=dtype_name,
        splits=splits,
        rollout_test_windows=rollout_test_windows,
        ood_test_windows=ood_test_windows,
        n_steering_controls=n_steering_controls,
    )
    clean = run1_clean_main(
        cfg=cfg,
        variant=variant,
        dtype_name=dtype_name,
        splits=splits,
        rollout_test_windows=rollout_test_windows,
    )
    return {"steering": steering, **clean}


@torch.inference_mode()
def _save_steering_rollout_artifact(
    model: nn.Module,
    win: TrajectoryWindow,
    layer: int,
    neuron_idx: int,
    neuron_std: float,
    target_observable: str,
    lens_stamp: np.ndarray,
    out_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    rollout_steps: int = 10,
) -> None:
    """Save raw rollout fields (GT, Base, Steered +2σ, Steered -2σ, Norm-Matched Random Control, Localized +2σ)."""
    _, _, _, down_lin = get_mlp_modules(model, layer)
    w_down = down_lin.weight.detach().float()
    d_mlp = w_down.shape[1]
    ctrl_n = (neuron_idx + 137) % d_mlp
    delta_op = 2.0 * neuron_std
    delta_ctrl = delta_op * (float(w_down[:, neuron_idx].norm().item()) / (float(w_down[:, ctrl_n].norm().item()) + 1e-12))

    x0 = win.x.unsqueeze(0).to(device=device, dtype=dtype)
    steps = max(1, rollout_steps)

    def _roll(setup_fn):
        x_ar = x0.clone()
        frames = []
        with temporary_hooks(model) as hm:
            if setup_fn is not None:
                setup_fn(hm)
            for _ in range(steps):
                yn = model(x_ar)
                frames.append(yn[0, 0].detach().float().cpu().numpy())
                x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
        return np.stack(frames, axis=0)  # (steps, H, W, 5)

    base_seq = _roll(None)
    pos_seq = _roll(lambda hm: hm.intervene_steer_neurons(layer, [neuron_idx], [delta_op], mode="add"))
    neg_seq = _roll(lambda hm: hm.intervene_steer_neurons(layer, [neuron_idx], [-delta_op], mode="add"))
    ctrl_seq = _roll(lambda hm: hm.intervene_steer_neurons(layer, [ctrl_n], [delta_ctrl], mode="add"))

    # Localized 2x2 center patch mask.
    with temporary_hooks(model) as hm:
        c0 = hm.record_mlp_activations(layers=[layer], to_cpu=True)
        _ = model(x0)
    _, tp, hp, wp, _ = c0["post"][layer].shape
    mask = torch.zeros((1, tp, hp, wp, 1), dtype=torch.float32)
    mask[:, :, max(0, hp // 2 - 1) : min(hp, hp // 2 + 1), max(0, wp // 2 - 1) : min(wp, wp // 2 + 1), :] = 1.0
    loc_seq = _roll(lambda hm: hm.intervene_steer_neurons(layer, [neuron_idx], [delta_op], mode="add", spatial_mask=mask))

    gt_seq = win.y[:steps].float().numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        input_prompt=win.x.float().numpy(),
        gt=gt_seq,
        base=base_seq,
        steered_pos=pos_seq,
        steered_neg=neg_seq,
        random_control=ctrl_seq,
        steered_local=loc_seq,
        direct_field_lens=lens_stamp,
        meta=json.dumps(
            {
                "dataset": win.dataset_name,
                "layer": layer,
                "neuron": neuron_idx,
                "ctrl_neuron": ctrl_n,
                "observable": target_observable,
                "delta_op": delta_op,
            }
        ),
    )


def run2_cross_scale_variant(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
) -> Dict[str, Any]:
    """Run 2: Cross-scale replication (Sparsity, Census selectivity, and top Steering) for one GPhyT scale."""
    logger = setup_run_logger(f"run2_scale_{variant}", cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    all_layers = list(range(num_layers))
    num_params = sum(p.numel() for p in model.parameters())

    sparsity = run_sparsity_and_privileged_basis_suite(
        model=model,
        discovery_windows=splits["discovery"][:24],
        test_windows=splits["test"][:24],
        layers=all_layers,
        device=device,
        dtype=dtype,
        k_fractions=(0.05, 0.10, 0.20, 0.50),
        orth_seeds=(101, 202),
        rollout_steps=1,
        include_pca=False,
        use_mean_baseline=True,
    )
    census = run_neuron_census(
        model=model,
        windows=splits["discovery"][:24],
        layers=all_layers,
        device=device,
        dtype=dtype,
        patch_size=cfg.patch_size,
    )
    census.pop("arrays", None)

    out = {
        "variant": variant,
        "dtype": dtype_name,
        "num_params": int(num_params),
        "num_layers": num_layers,
        "d_mlp": int(MODEL_VARIANTS[variant]["mlp_dim"]),
        "total_mlp_neurons": int(num_layers * int(MODEL_VARIANTS[variant]["mlp_dim"])),
        "sparsity": sparsity,
        "census": census,
    }
    _save_json(cfg.results_dir / f"run2_scale_{variant}.json", out)
    logger.info(
        "Run 2 GPhyT-%s complete: intact NMSE=%.5f | native_corr=%.4f vs rand=%.4f",
        variant,
        sparsity["intact"]["nmse_ci"]["mean"],
        census["overall_native_corr_ci"]["mean"],
        census["overall_random_corr_ci"]["mean"],
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run3_sae_and_probe_baselines(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    seeds: Sequence[int] = (0, 1, 2),
    k_values: Sequence[int] = (16, 32, 64),
    expansion: int = 4,
    train_steps: int = 500,
) -> Dict[str, Any]:
    """Run 3: Multi-seed BatchTopK SAE baselines, Goodfire near-copy/unique ablation, & Sparse Linear Probes."""
    logger = setup_run_logger(f"run3_sae_probes_{variant}", cfg.logs_dir)
    live = LiveMetricsWriter(cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    rep_layers = _select_representative_layers(num_layers)

    sae_results: Dict[str, Any] = {}
    probe_results: Dict[str, Any] = {}

    for l in rep_layers:
        logger.info("Run 3 Layer %d: Harvesting Discovery/Val/Test activations...", l)
        tr_acts, tr_obs = _collect_layer_activations_and_obs(model, splits["discovery"][:32], l, device, dtype, max_tokens=12288)
        va_acts, _ = _collect_layer_activations_and_obs(model, splits["val"][:12], l, device, dtype, max_tokens=4096)
        te_acts, te_obs = _collect_layer_activations_and_obs(model, splits["test"][:16], l, device, dtype, max_tokens=4096)

        # Sparse linear probes (Walrus `arXiv:2606.11657` comparison) on this layer.
        probe_results[f"L{l}"] = run_sparse_linear_probes(
            tr_acts.numpy()[:4096],
            tr_obs[:4096],
            te_acts.numpy()[:2048],
            te_obs[:2048],
            alpha=0.05,
        )

        # Multi-seed BatchTopK SAEs (default k=32, 4x expansion, 3 seeds).
        seed_audits = []
        for s in seeds:
            ckpt_p = cfg.ckpt_dir / "saes" / f"sae_{variant}_L{l}_exp{expansion}_k32_s{s}.pt"
            sae, tr_meta = train_batchtopk_sae(
                train_acts=tr_acts,
                val_acts=va_acts,
                expansion_factor=expansion,
                k=32,
                steps=train_steps,
                batch_size=512,
                lr=1e-3,
                seed=s,
                device=device,
                checkpoint_path=ckpt_p,
                metrics_writer=live,
                phase_label=f"R3_SAE_{variant}_L{l}_s{s}",
            )
            audit = evaluate_sae_goodfire_audit(
                model=model,
                sae=sae,
                layer=l,
                test_windows=splits["test"][:20],
                device=device,
                dtype=dtype,
            )
            h2h = None
            if s == seeds[0]:
                h2h = evaluate_sae_vs_native_head_to_head(
                    model=model,
                    sae=sae,
                    layer=l,
                    disc_acts=tr_acts,
                    disc_obs=tr_obs,
                    test_windows=splits["test"][:12],
                    device=device,
                    dtype=dtype,
                )
            logger.info(
                "  L%d seed=%d | val_fvu=%.4f dead=%.1f%% | near_copy(>0.8)=%.1f%% mass=%.1f%% | full=%.3fx keep_aligned=%.3fx keep_unique=%.3fx",
                l,
                s,
                tr_meta["final"].get("val_fvu", 0.0),
                100.0 * tr_meta["final"].get("dead_latent_frac", 0.0),
                100.0 * audit["near_copy_atom_frac_gt_08"],
                100.0 * audit["near_copy_activity_mass_frac_gt_08"],
                audit["full_sae_ratio"],
                audit["ablate_unique_keep_aligned_ratio"],
                audit["ablate_aligned_keep_unique_ratio"],
            )
            seed_audits.append({"seed": s, "train": tr_meta["final"], "audit": audit, "head_to_head": h2h})
            del sae
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Hyperparameter sweep over k_values on the middle representative layer (seed 0).
        k_sweep = []
        if l == rep_layers[len(rep_layers) // 2]:
            for kv in k_values:
                ckpt_p = cfg.ckpt_dir / "saes" / f"sae_{variant}_L{l}_exp{expansion}_k{kv}_sweep.pt"
                sae_k, meta_k = train_batchtopk_sae(
                    train_acts=tr_acts,
                    val_acts=va_acts,
                    expansion_factor=expansion,
                    k=kv,
                    steps=train_steps,
                    batch_size=512,
                    lr=1e-3,
                    seed=0,
                    device=device,
                    checkpoint_path=ckpt_p,
                    metrics_writer=live,
                    phase_label=f"R3_SAE_sweep_{variant}_L{l}_k{kv}",
                )
                audit_k = evaluate_sae_goodfire_audit(
                    model=model,
                    sae=sae_k,
                    layer=l,
                    test_windows=splits["test"][:16],
                    device=device,
                    dtype=dtype,
                )
                k_sweep.append({"k": kv, "train": meta_k["final"], "audit": audit_k})
                del sae_k
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        sae_results[f"L{l}"] = {"seed_runs": seed_audits, "k_sweep": k_sweep}

    out = {"variant": variant, "dtype": dtype_name, "sae": sae_results, "sparse_probes": probe_results}
    _save_json(cfg.results_dir / f"run3_sae_probes_{variant}.json", out)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run4_ablations(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    top_steered: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run 4: Controlled ablations (zero vs mean, GELU positive vs negative trough, clamp vs add, single vs circuit)."""
    logger = setup_run_logger(f"run4_ablations_{variant}", cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    all_layers = list(range(len(model.attention_blocks)))
    disc_wins = splits["discovery"][:24]
    test_wins = splits["test"][:24]

    # 1. Zero-ablation vs Mean-ablation at Top-10% & Top-20%.
    zero_abl = run_sparsity_and_privileged_basis_suite(
        model, disc_wins, test_wins, all_layers, device, dtype,
        k_fractions=(0.05, 0.10, 0.20), orth_seeds=(101,), rollout_steps=1,
        include_pca=False, use_mean_baseline=False,
    )
    mean_abl = run_sparsity_and_privileged_basis_suite(
        model, disc_wins, test_wins, all_layers, device, dtype,
        k_fractions=(0.05, 0.10, 0.20), orth_seeds=(101,), rollout_steps=1,
        include_pca=False, use_mean_baseline=True,
    )

    # 2. GELU Sign-Regime Ablation: ablate ONLY negative trough (a < 0) vs ONLY positive activations (a > 0).
    intact = evaluate_model_on_windows(model, test_wins, device, dtype, rollout_steps=1)

    def _ablate_neg(hm):
        for l in all_layers:
            hm.attach_post_gelu_hook(l, lambda a: torch.clamp(a, min=0.0))

    def _ablate_pos(hm):
        for l in all_layers:
            hm.attach_post_gelu_hook(l, lambda a: torch.clamp(a, max=0.0))

    res_no_neg = evaluate_model_on_windows(model, test_wins, device, dtype, _ablate_neg, rollout_steps=1)
    res_no_pos = evaluate_model_on_windows(model, test_wins, device, dtype, _ablate_pos, rollout_steps=1)

    # 3. Steering Mode Ablation (clamp vs additive) on top 4 verified H6 neurons across depths.
    ranked_steered = sorted(
        top_steered,
        key=lambda r: (
            int(r.get("criteria", {}).get("passes_all_h6", False)),
            int(r.get("criteria", {}).get("passes_h6_broadcast", False)),
            abs(r.get("vs_random_neurons", {}).get("z_score", 0.0)),
        ),
        reverse=True,
    )
    # Pick diverse top verified knobs (strict local + deep vorticity + L9 clock dial).
    picked: List[Dict[str, Any]] = []
    seen_obs = set()
    for e in ranked_steered:
        if e["target_observable"] not in seen_obs or len(picked) < 2:
            picked.append(e)
            seen_obs.add(e["target_observable"])
        if len(picked) >= 4:
            break

    steering_mode_ablations = []
    for entry in picked:
        res_clamp = validate_steered_neuron(
            model=model,
            test_windows=test_wins[:12],
            layer=entry["layer"],
            neuron_idx=entry["neuron"],
            neuron_std=entry["neuron_std"],
            neuron_mean=entry["neuron_mean"],
            target_observable=entry["target_observable"],
            device=device,
            dtype=dtype,
            alphas=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            operating_alpha=2.0,
            n_random_controls=15,
            rollout_steps=6,
            steering_mode="clamp",
            seed=cfg.seed,
        )
        steering_mode_ablations.append(
            {
                "layer": entry["layer"],
                "neuron": entry["neuron"],
                "observable": entry["target_observable"],
                "add_shift": entry["operating_target_shift"],
                "add_mono_rho": entry["monotonicity_spearman_rho"],
                "add_z_vs_rand": entry["vs_random_neurons"]["z_score"],
                "clamp_shift": res_clamp["operating_target_shift"],
                "clamp_mono_rho": res_clamp["monotonicity_spearman_rho"],
                "clamp_z_vs_rand": res_clamp["vs_random_neurons"]["z_score"],
            }
        )

    # 4. Single-Neuron vs. Multi-Neuron Coherent Pair Steering & Impulse vs. Sustained Rollout Steering.
    from gphyt_interp.observables import compute_global_observable_scalars

    pair_ablations = []
    by_obs: Dict[str, List[Dict[str, Any]]] = {}
    for e in ranked_steered:
        by_obs.setdefault(e["target_observable"], []).append(e)
    for obs_name in ("temporal_rate", "vorticity", "vel_x", "vel_y"):
        cands = by_obs.get(obs_name, [])
        same_l = [c for c in cands if c["layer"] == cands[0]["layer"]] if cands else []
        if len(same_l) >= 2:
            a, b = same_l[0], same_l[1]
            sign_b = 1.0 if (a["operating_target_shift"] * b["operating_target_shift"] >= 0) else -1.0
            sh_a, sh_b, sh_ab = [], [], []
            with torch.inference_mode():
                for w in test_wins[:12]:
                    x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
                    y0 = model(x)
                    base_v = float(compute_global_observable_scalars(y0, last_input_frame=x[:, -1:])[obs_name].item())
                    for idxs, deltas, bucket in (
                        ([a["neuron"]], [2.0 * a["neuron_std"]], sh_a),
                        ([b["neuron"]], [sign_b * 2.0 * b["neuron_std"]], sh_b),
                        ([a["neuron"], b["neuron"]], [2.0 * a["neuron_std"], sign_b * 2.0 * b["neuron_std"]], sh_ab),
                    ):
                        with temporary_hooks(model) as hm:
                            hm.intervene_steer_neurons(a["layer"], idxs, deltas, mode="add")
                            ys = model(x)
                        bucket.append(float(compute_global_observable_scalars(ys, last_input_frame=x[:, -1:])[obs_name].item()) - base_v)
            pair_ablations.append(
                {
                    "layer": a["layer"],
                    "observable": obs_name,
                    "neuron_a": a["neuron"],
                    "neuron_b": b["neuron"],
                    "sign_b": sign_b,
                    "shift_a": float(np.mean(sh_a)),
                    "shift_b": float(np.mean(sh_b)),
                    "shift_pair": float(np.mean(sh_ab)),
                    "additivity_ratio": float(np.mean(sh_ab) / (np.mean(sh_a) + np.mean(sh_b) + 1e-12)),
                }
            )

    # Impulse (step 1 only) vs Sustained (all 10 steps) steering rollout on top verified knob.
    impulse_vs_sustained = {}
    if picked:
        top0 = picked[0]
        x0 = test_wins[0].x.unsqueeze(0).to(device=device, dtype=dtype)
        with torch.inference_mode():
            for mode_lbl in ("base", "impulse_t1", "sustained_10"):
                x_ar = x0.clone()
                vals = []
                for step_i in range(10):
                    with temporary_hooks(model) as hm:
                        if mode_lbl == "sustained_10" or (mode_lbl == "impulse_t1" and step_i == 0):
                            hm.intervene_steer_neurons(top0["layer"], [top0["neuron"]], [2.0 * top0["neuron_std"]], mode="add")
                        yn = model(x_ar)
                    vals.append(float(compute_global_observable_scalars(yn, last_input_frame=x_ar[:, -1:])[top0["target_observable"]].item()))
                    x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
                impulse_vs_sustained[mode_lbl] = vals
        impulse_vs_sustained["neuron"] = f"L{top0['layer']} N{top0['neuron']} ({top0['target_observable']})"

    intact_m = max(intact["nmse_ci"]["mean"], 1e-12)
    out = {
        "variant": variant,
        "intact_nmse": intact["nmse_ci"],
        "zero_vs_mean_ablation": {"zero": zero_abl["topk_sweep"], "mean": mean_abl["topk_sweep"]},
        "gelu_sign_ablation": {
            "remove_negative_trough_nmse": res_no_neg["nmse_ci"],
            "remove_negative_trough_ratio": float(res_no_neg["nmse_ci"]["mean"] / intact_m),
            "remove_positive_tail_nmse": res_no_pos["nmse_ci"],
            "remove_positive_tail_ratio": float(res_no_pos["nmse_ci"]["mean"] / intact_m),
        },
        "steering_mode_add_vs_clamp": steering_mode_ablations,
        "pair_circuit_steering": pair_ablations,
        "impulse_vs_sustained_rollout": impulse_vs_sustained,
    }
    _save_json(cfg.results_dir / f"run4_ablations_{variant}.json", out)
    logger.info("Run 4 ablations complete -> saved run4_ablations_%s.json", variant)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
