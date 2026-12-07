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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    estimate_discovery_neuron_baselines,
    evaluate_model_on_windows,
    rotation_roundtrip_floor,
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


def _split_provenance(
    splits: Dict[str, Sequence[TrajectoryWindow]],
    ood_windows: Optional[Sequence[TrajectoryWindow]] = None,
) -> Dict[str, Any]:
    """Record exact dataset names, unique trajectory counts, and window counts per split for audit traceability."""
    prov: Dict[str, Any] = {}
    for split_name, wins in splits.items():
        ds_list = sorted({w.dataset_name for w in wins})
        trajs = sorted({w.unique_traj_key for w in wins})
        prov[split_name] = {
            "datasets": ds_list,
            "n_trajectories": len(trajs),
            "n_windows": len(wins),
            "per_dataset_trajectories": {
                d: len({w.trajectory_id for w in wins if w.dataset_name == d}) for d in ds_list
            },
        }
    if ood_windows is not None:
        ood_ds = sorted({w.dataset_name for w in ood_windows})
        ood_trajs = sorted({w.unique_traj_key for w in ood_windows})
        prov["ood_test"] = {
            "datasets": ood_ds,
            "n_trajectories": len(ood_trajs),
            "n_windows": len(ood_windows),
            "per_dataset_trajectories": {
                d: len({w.trajectory_id for w in ood_windows if w.dataset_name == d}) for d in ood_ds
            },
        }
    return prov


@torch.inference_mode()
def _estimate_layer_neuron_means(
    model: nn.Module,
    discovery_windows: Sequence[TrajectoryWindow],
    layers: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[int, np.ndarray]:
    """Compute exact per-neuron Discovery means across specified layers for unbiased control clamping."""
    unique_layers = sorted(set(layers))
    if not unique_layers:
        return {}
    d_mlp = model.attention_blocks[unique_layers[0]].mlp.mlp[0].out_features
    sums = {l: torch.zeros(d_mlp, dtype=torch.float64) for l in unique_layers}
    n_tok = 0
    for win in discovery_windows:
        x = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=unique_layers, store_pre_gelu=False, to_cpu=True)
            _ = model(x)
        for l in unique_layers:
            flat = cache["post"][l].reshape(-1, d_mlp).to(torch.float64)
            sums[l] += flat.sum(dim=0)
        n_tok += cache["post"][unique_layers[0]].numel() // d_mlp
    return {l: (sums[l] / max(n_tok, 1)).numpy().astype(np.float32) for l in unique_layers}


def _glass_delta(target: float, controls: Sequence[float]) -> float:
    """(|target| - mean|controls|) / sd|controls|: the preregistered H6 "Cohen's d" for one target unit."""
    a = np.abs(np.asarray(controls, dtype=np.float64))
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return float((abs(float(target)) - a.mean()) / sd) if sd > 0 else float("inf")


def frozen_shortlist_from_verified(path: Path) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]], int]:
    """Rebuild the frozen Run-1A shortlist and its high-power subset from a stored `run1_steering_verified_*.json`.

    Local explanation:
        Each stored row keeps the candidate's layer, neuron, Discovery mean/std, target observable and screening
        score, i.e. every key `run1_steer_main` reads from a shortlist entry. Units verified with the largest
        control count (M = 100 in the published run, versus 30 for the rest) form the high-power set.
    Global context:
        The published verification (21 frozen candidates, M = 100 on the top 8) could not be re-run from the CLI;
        `--phase run1_steer --frozen-from <file>` now feeds this shortlist back in (audit 2026-12-06 plan, Step 2).
    """
    rows = json.loads(Path(path).read_text())["verified_neurons"]
    shortlist = [{"layer": int(r["layer"]), "neuron": int(r["neuron"]), "neuron_mean": float(r["neuron_mean"]),
                  "neuron_std": float(r["neuron_std"]), "observable": str(r["target_observable"]),
                  "screening_composite": float(r.get("screening_composite", 0.0))} for r in rows]
    n_hp = max(len(r["random_neuron_shifts"]) for r in rows)
    high_power = [(int(r["layer"]), int(r["neuron"])) for r in rows if len(r["random_neuron_shifts"]) == n_hp]
    return shortlist, high_power, n_hp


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
    frozen_shortlist: Optional[Sequence[Dict[str, Any]]] = None,
    high_power_neurons: Optional[Sequence[Tuple[int, int]]] = None,
    high_power_controls: int = 100,
) -> Dict[str, Any]:
    """Experiment 1A (FIRST EXPERIMENT): Discover & causally validate steerable native physics neurons.

    Global context:
        Runs immediately after Run 0 locks our largest fitting model so we find
        and rigorously validate steerable native neurons (across 11 physical
        observables, with norm-matched random controls, active-channel localized
        2x2 patch steering, signed counterfactual activation patching, Discovery-
        mean-clamped necessity, bounded 10-step rollouts, and zero-shot OOD
        transfer) before the longer sparsity/census/SAE sweeps. When
        `frozen_shortlist` is supplied, strictly re-verifies those frozen
        Validation candidates with zero test-peeking.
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
    provenance = _split_provenance(splits, ood_test_windows)

    if frozen_shortlist is not None:
        shortlist = [dict(c) for c in frozen_shortlist]
        needed_layers = sorted({int(c["layer"]) for c in shortlist})
        logger.info("R1.6: Re-using %d frozen Validation candidates; computing exact Discovery layer means on %d layers...", len(shortlist), len(needed_layers))
        layer_means = _estimate_layer_neuron_means(model, disc_wins[:24], needed_layers, device, dtype)
    else:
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
        layer_means = {int(k): np.asarray(v, dtype=np.float32) for k, v in screen_res["neuron_means"].items()}
        _save_json(
            cfg.results_dir / f"run1_steering_screen_{variant}.json",
            {
                "variant": variant,
                "split_provenance": provenance,
                "n_discovery_windows": screen_res["n_discovery_windows"],
                "candidates_by_observable": screen_res["candidates_by_observable"],
            },
        )

        # ---- Step 2: Fast Validation-split shortlisting (zero test peeking!) ----
        logger.info("R1.6b: Freezing steering shortlist on Validation split (%d val windows)...", len(val_wins))
        shortlist = []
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

    # ---- Step 3: Full Preregistered H6 Causal Steering Validation on ALL Held-Out ID Test & Zero-Shot OOD ----
    hp_set = {(int(l), int(n)) for l, n in (high_power_neurons or ())}
    id_eval_wins = test_wins[:24]
    ood_eval_wins = ood_test_windows[:18]
    logger.info(
        "R1.7: Running full H6 causal steering validation on %d frozen candidates (%d ID test wins / %d trajs; %d OOD wins)...",
        len(shortlist),
        len(id_eval_wins),
        len({w.unique_traj_key for w in id_eval_wins}),
        len(ood_eval_wins),
    )
    verified_list: List[Dict[str, Any]] = []
    raw_p_neurons: List[float] = []
    raw_p_dirs: List[float] = []

    for ci, cand in enumerate(shortlist):
        cand_layer = int(cand["layer"])
        cand_neuron = int(cand["neuron"])
        n_ctrl_here = high_power_controls if (cand_layer, cand_neuron) in hp_set else n_steering_controls
        logger.info(
            "  [%d/%d] Validating L%d N%d -> %s (M=%d controls)",
            ci + 1,
            len(shortlist),
            cand_layer,
            cand_neuron,
            cand["observable"],
            n_ctrl_here,
        )
        res_id = validate_steered_neuron(
            model=model,
            test_windows=id_eval_wins,
            layer=cand_layer,
            neuron_idx=cand_neuron,
            neuron_std=float(cand["neuron_std"]),
            neuron_mean=float(layer_means[cand_layer][cand_neuron]) if cand_layer in layer_means else float(cand["neuron_mean"]),
            target_observable=str(cand["observable"]),
            device=device,
            dtype=dtype,
            alphas=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
            operating_alpha=2.0,
            n_random_controls=n_ctrl_here,
            rollout_steps=10,
            seed=cfg.seed,
            layer_neuron_means=layer_means.get(cand_layer),
        )
        res_ood = None
        if ood_eval_wins:
            res_ood = validate_steered_neuron(
                model=model,
                test_windows=ood_eval_wins,
                layer=cand_layer,
                neuron_idx=cand_neuron,
                neuron_std=float(cand["neuron_std"]),
                neuron_mean=float(cand["neuron_mean"]),
                target_observable=str(cand["observable"]),
                device=device,
                dtype=dtype,
                alphas=(-2.0, 0.0, 2.0),
                operating_alpha=2.0,
                n_random_controls=20,
                rollout_steps=10,
                seed=cfg.seed + 55,
                layer_neuron_means=layer_means.get(cand_layer),
            )

        lens_l = compute_direct_field_lens(model, cand_layer)
        neuron_stamp = lens_l[cand_neuron].numpy().tolist()

        entry = {
            **res_id,
            "ood_transfer": res_ood,
            "direct_field_lens_l2": float(lens_l[cand_neuron].norm().item()),
            "screening_composite": float(cand.get("composite_score", cand.get("screening_composite", 0.0))),
        }
        verified_list.append(entry)
        raw_p_neurons.append(res_id["vs_random_neurons"]["p_value"])
        raw_p_dirs.append(res_id["vs_random_directions"]["p_value"])
        logger.info(
            "    -> rho=%+.2f | z_rn=%+.2f (p_perm=%.4f shapiro=%.2g) z_rd=%+.2f | loc=%.1f%% s3=%.1f%% (%.1fx) | OOD_z=%s | H6_local=%s H6_bcast=%s",
            res_id["monotonicity_spearman_rho"],
            res_id["vs_random_neurons"]["z_score"],
            res_id["vs_random_neurons"]["p_value"],
            res_id["vs_random_neurons"]["shapiro_p"],
            res_id["vs_random_directions"]["z_score"],
            100.0 * res_id["localized_patch_energy_frac"],
            100.0 * res_id["localized_step3_energy_frac"],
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
                "split_provenance": provenance,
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
                "layer": cand_layer,
                "neuron": cand_neuron,
                "observable": cand["observable"],
                "z_vs_rand": res_id["vs_random_neurons"]["z_score"],
                "passes_h6": res_id["criteria"]["passes_all_h6"],
            },
        )
        if res_id["criteria"]["passes_all_h6"] or res_id["criteria"]["passes_h6_broadcast"] or ci < 6:
            _save_steering_rollout_artifact(
                model=model,
                win=rollout_test_windows[0] if rollout_test_windows else test_wins[0],
                layer=cand_layer,
                neuron_idx=cand_neuron,
                neuron_std=float(cand["neuron_std"]),
                target_observable=str(cand["observable"]),
                lens_stamp=np.asarray(neuron_stamp, dtype=np.float32),
                out_path=cfg.results_dir / f"rollout_L{cand_layer}_N{cand_neuron}_{cand['observable']}.npz",
                device=device,
                dtype=dtype,
                rollout_steps=min(15, rollout_test_windows[0].y.shape[0] if rollout_test_windows else 1),
            )

    # Holm-Bonferroni adjusted p-values are COMPUTED for C2 (permutation + Student-t) and C5 (patch + ablation)
    # across all candidates, but the AMENDED (post-hoc, 2026-12-05) criteria below only USE the Holm-adjusted
    # Student-t (and only when controls pass Shapiro-Wilk); C2 otherwise uses |z| > 1.5 + raw p < 0.05 and C5
    # uses raw p < 0.05 inside `validate_steered_neuron`. The LITERAL preregistered flags (Holm p_adj < 0.001 +
    # Glass's Delta > 1.5 for C2, strict > 0.60 for C4, Holm patch p_adj < 0.01 for C5) are stored next to them.
    # See reports/preregistration-addendum-2026-12-06.md §1.
    adj_n = holm_bonferroni(raw_p_neurons)
    adj_d = holm_bonferroni(raw_p_dirs)
    adj_nt = holm_bonferroni([r["vs_random_neurons"]["p_value_t"] for r in verified_list])
    adj_dt = holm_bonferroni([r["vs_random_directions"]["p_value_t"] for r in verified_list])
    adj_patch = holm_bonferroni([r["counterfactual_patch_vs_random"]["p_value"] for r in verified_list])
    adj_ablate = holm_bonferroni([r["mean_ablation_vs_random"]["p_value"] for r in verified_list])
    for row, pn, pd, pnt, pdt, pp, pa in zip(verified_list, adj_n, adj_d, adj_nt, adj_dt, adj_patch, adj_ablate):
        rn = row["vs_random_neurons"]
        rd = row["vs_random_directions"]
        rn["p_adj_holm"] = pn
        rd["p_adj_holm"] = pd
        rn["p_t_adj_holm"] = pnt
        rd["p_t_adj_holm"] = pdt
        row["counterfactual_patch_vs_random"]["p_adj_holm"] = pp
        row["mean_ablation_vs_random"]["p_adj_holm"] = pa

        # Enforce Holm-adjusted Student-t when controls are Gaussian; otherwise require non-parametric exceedance.
        c2_rn_ok = bool(
            abs(rn["z_score"]) > 1.5
            and rn["p_value"] < 0.05
            and (pnt < 0.001 if rn.get("controls_normal", False) else rn.get("ratio_to_max_control", 0.0) > 1.0)
        )
        c2_rd_ok = bool(
            abs(rd["z_score"]) > 1.5
            and rd["p_value"] < 0.05
            and (pdt < 0.001 if rd.get("controls_normal", False) else rd.get("ratio_to_max_control", 0.0) > 1.0)
        )
        c = row["criteria"]
        c["c2_literal"] = bool(
            pn < 0.001 and pd < 0.001
            and _glass_delta(row["operating_target_shift"], row["random_neuron_shifts"]) > 1.5
            and _glass_delta(row["operating_target_shift"], row["random_direction_shifts"]) > 1.5
        )
        c["c4_literal"] = bool(row["localized_patch_energy_frac"] > 0.60)
        c["c5_literal"] = bool(row["mean_ablation_signed_shift"] > 0.0 or pp < 0.01)
        c["passes_literal_prereg"] = bool(c["c1_monotonic"] and c["c2_literal"] and c["c3_spec_and_rollout"] and c["c4_literal"] and c["c5_literal"])
        c["c2_vs_controls"] = bool(c2_rn_ok and c2_rd_ok)
        c["c2_perm_holm_lt_005"] = bool(pn < 0.05 and pd < 0.05)
        c["c2_parametric_t_holm_lt_0001"] = bool(pnt < 0.001 and pdt < 0.001)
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
    # Include all local passes, deep-localized broadcast passes, AND global domain-wide dials passing C1+C2+C3+C5.
    top_for_synth = [
        r
        for r in verified_list
        if r["criteria"]["passes_all_h6"]
        or r["criteria"]["passes_h6_broadcast"]
        or (
            r["criteria"]["c1_monotonic"]
            and r["criteria"]["c2_vs_controls"]
            and r["criteria"]["c3_spec_and_rollout"]
            and r["criteria"]["c5_necessity_or_patch"]
        )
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
        "split_provenance": provenance,
        "n_shortlisted": len(verified_list),
        "n_passing_all_h6": n_passing,
        "n_passing_h6_broadcast": n_broadcast,
        "n_id_discovery_windows": len(disc_wins),
        "n_id_val_windows": len(val_wins),
        "n_id_test_windows": len(id_eval_wins),
        "n_id_test_trajectories": len({w.unique_traj_key for w in id_eval_wins}),
        "n_ood_test_windows": len(ood_eval_wins),
        "n_ood_test_trajectories": len({w.unique_traj_key for w in ood_eval_wins}),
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


def _run1_sparsity_stage(cfg: InterpConfig, variant: str, dtype_name: str, model: nn.Module, disc_wins: Sequence[TrajectoryWindow],
                         test_wins: Sequence[TrajectoryWindow], rollout_test_windows: Sequence[TrajectoryWindow],
                         layers: List[int], device: torch.device, dtype: torch.dtype, provenance: Dict[str, Any],
                         logger: Any) -> Dict[str, Any]:
    """R1.1: 1-step and 10-step sparsity / privileged-basis sweeps; writes run1_sparsity_<variant>.json, returns 1-step."""
    logger.info(
        "R1.1: Running 1-step (%d test wins / %d trajs) & 10-step (%d rollout wins) sparsity sweeps across %d layers...",
        len(test_wins), len({w.unique_traj_key for w in test_wins}), len(rollout_test_windows), len(layers),
    )
    sparsity_1step = run_sparsity_and_privileged_basis_suite(
        model=model,
        discovery_windows=disc_wins[:36],
        test_windows=list(test_wins),
        layers=layers,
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
        test_windows=list(rollout_test_windows)[:18],
        layers=layers,
        device=device,
        dtype=dtype,
        k_fractions=(0.05, 0.10, 0.20, 0.50),
        orth_seeds=(101, 202, 303),
        rollout_steps=10,
        include_pca=True,
        use_mean_baseline=True,
    )
    _save_json(
        cfg.results_dir / f"run1_sparsity_{variant}.json",
        {"variant": variant, "dtype": dtype_name, "split_provenance": provenance, "step1": sparsity_1step, "rollout10": sparsity_10step},
    )
    logger.info("R1.1 complete -> saved run1_sparsity_%s.json", variant)
    return sparsity_1step


def run1_clean_main(
    cfg: InterpConfig,
    variant: str,
    dtype_name: str,
    splits: Dict[str, List[TrajectoryWindow]],
    rollout_test_windows: Sequence[TrajectoryWindow],
    ood_test_windows: Optional[Sequence[TrajectoryWindow]] = None,
) -> Dict[str, Any]:
    """Experiment 1B: Goodfire Already-Clean pillars (Sparsity, Rotation, Census, Subcircuits, Recovery).

    Global context:
        Discovery windows NEVER include 100% held-out zero-shot OOD physics
        (`turbulent_radiative_layer_2D`), while sparsity evaluation tests on ALL
        held-out split trajectories plus optional zero-shot OOD trajectories
        (yielding `N_test >= 12`, resolving the Holm-Bonferroni Wilcoxon power
        floor) and enables PCA on BOTH 1-step and 10-step rollouts.
    """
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
    test_wins = list(splits["test"])
    all_eval_test_wins = test_wins + (list(ood_test_windows) if ood_test_windows else [])
    provenance = _split_provenance(splits, ood_test_windows)

    # Stage-level resume (runs > 30 min must survive an OS restart): a stage whose result file already exists in
    # cfg.results_dir is loaded instead of recomputed. Each stage is seeded, so resuming gives the same files.
    def _done(name: str) -> Optional[Dict[str, Any]]:
        path = cfg.results_dir / f"run1_{name}_{variant}.json"
        if not path.exists():
            return None
        logger.info("Resume: %s exists, skipping that stage", path.name)
        return json.loads(path.read_text(encoding="utf-8"))

    # ---- R1.1: Pillar 1 Functional Sparsity & Privileged-Basis Suite (1-step & 10-step rollout, WITH PCA!) ----
    prev = _done("sparsity")
    if prev is not None:
        sparsity_1step = prev["step1"]
    else:
        sparsity_1step = _run1_sparsity_stage(cfg, variant, dtype_name, model, disc_wins, all_eval_test_wins, rollout_test_windows,
                                              all_layers, device, dtype, provenance, logger)
        live.emit("R1.1_sparsity", 1, {"variant": variant, "intact_nmse": sparsity_1step["intact"]["nmse_ci"]["mean"]})

    # ---- R1.2: Lie-Algebra Rotational Kurtosis Recovery across early/mid/late layers (n_null=1000) ----
    logger.info("R1.2: Running Lie-algebra rotational recovery (n_null=1000) on representative layers %s...", rep_layers)
    prev = _done("rotation")
    rot_results: Dict[str, Any] = prev["layers"] if prev is not None else {}
    for l in ([] if prev is not None else rep_layers):
        acts_l, _ = _collect_layer_activations_and_obs(model, disc_wins[:24], l, device, dtype, max_tokens=4096)
        rot_l = run_cayley_rotational_recovery(
            acts_l, subspace_dim=128, steps=350, lr=0.05, seeds=(0, 1, 2), n_null=1000, device=device
        )
        rot_results[f"L{l}"] = rot_l
        logger.info(
            "  Layer %d rotational recovery: mean_cos=%.4f (null=%.4f, n_null=%d, p=%.4f)",
            l,
            rot_l["mean_hungarian_cos"],
            rot_l["null_mean_cos"],
            rot_l["n_null"],
            rot_l["p_value_vs_null"],
        )
    if prev is None:
        _save_json(
            cfg.results_dir / f"run1_rotation_{variant}.json",
            {"variant": variant, "split_provenance": provenance, "layers": rot_results},
        )

    # ---- R1.3: Full-Model Neuron Census (Pearson |r|, Spearman |rho|, Tail Purity, Direct Field Lens) ----
    logger.info("R1.3: Running full-model neuron census across all %d layers...", num_layers)
    census_npz = cfg.results_dir / f"run1_census_{variant}.npz"
    prev = _done("census") if census_npz.exists() else None
    if prev is not None:
        census_res = prev
        with np.load(census_npz) as z:
            census_arrays = {k: z[k] for k in z.files}
    else:
        census_res = run_neuron_census(
            model=model,
            windows=disc_wins[:40],
            layers=all_layers,
            device=device,
            dtype=dtype,
            patch_size=cfg.patch_size,
        )
        census_arrays = census_res.pop("arrays")
        np.savez_compressed(census_npz, **census_arrays)
        _save_json(
            cfg.results_dir / f"run1_census_{variant}.json",
            {"variant": variant, "split_provenance": provenance, **census_res},
        )
    logger.info(
        "R1.3 complete: Pearson native=%.4f vs rnd=%.4f | Spearman native=%.4f vs rnd=%.4f (p=%.4g)",
        census_res["overall_native_corr_ci"]["mean"],
        census_res["overall_random_corr_ci"]["mean"],
        census_res["overall_native_spearman_ci"]["mean"],
        census_res["overall_random_spearman_ci"]["mean"],
        census_res["overall_spearman_stat"]["p_value"],
    )

    # ---- R1.4 & R1.5: Stratified Subcircuits/Modes + Held-Out Detection AUROC & Recovery Score ----
    # Tags `top` vs unbiased `rand` native subsets explicitly so unbiased comparisons are first-class!
    logger.info("R1.4/R1.5: Analyzing subcircuits, Leiden modes, detection AUROC & ablation recovery...")
    subcircuit_out: Dict[str, Any] = {}
    recovery_out: Dict[str, Any] = {}
    rng = np.random.default_rng(cfg.seed)
    prev_sub, prev_rec = _done("subcircuits"), _done("eval_recovery")
    if prev_sub is not None and prev_rec is not None:  # both files written together at the end of this stage
        subcircuit_out, recovery_out = prev_sub["layers"], prev_rec["layers"]
    for l in ([] if prev_sub is not None and prev_rec is not None else rep_layers):
        d_mlp = model.attention_blocks[l].mlp.mlp[0].out_features
        corrs_l = census_arrays[f"L{l}_native_max_abs_corr"]
        top20 = np.argsort(corrs_l)[-20:][::-1].tolist()
        rem = [i for i in range(d_mlp) if i not in set(top20)]
        rand20 = rng.choice(rem, size=min(20, len(rem)), replace=False).tolist()
        strat_neurons = top20 + rand20
        strat_groups = ["top"] * len(top20) + ["rand"] * len(rand20)

        sub_l = analyze_subcircuits_and_modes(
            model=model,
            windows=disc_wins[:24],
            target_layer=l,
            neuron_indices=strat_neurons,
            device=device,
            dtype=dtype,
            n_firings_per_unit=28,
            seed=cfg.seed,
            unit_groups=strat_groups,
        )
        subcircuit_out[f"L{l}"] = sub_l

        rec_l = evaluate_rules_detection_and_recovery(
            model=model,
            discovery_windows=disc_wins[:24],
            test_windows=all_eval_test_wins[:24],
            layer=l,
            neuron_indices=strat_neurons,
            device=device,
            dtype=dtype,
            patch_size=cfg.patch_size,
            seed=cfg.seed,
            unit_groups=strat_groups,
        )
        recovery_out[f"L{l}"] = rec_l
        unb_rec = rec_l["summary"].get("unbiased_rand_subset", rec_l["summary"])
        logger.info(
            "  Layer %d: modes=%.2f vs rnd=%.2f | unbiased AUROC=%.3f vs rnd=%.3f (MWU p=%.3f) | Recovery med=%.3f vs rnd=%.3f",
            l,
            sub_l["summary"]["native_modes_mean"]["mean"],
            sub_l["summary"]["random_modes_mean"]["mean"],
            unb_rec["native_auroc_ci"]["mean"],
            unb_rec["random_auroc_ci"]["mean"],
            unb_rec["stat_auroc_native_gt_random"]["p_value"],
            rec_l["summary"]["native_recovery_median_ci"]["median"],
            rec_l["summary"]["random_recovery_median_ci"]["median"],
        )
    _save_json(
        cfg.results_dir / f"run1_subcircuits_{variant}.json",
        {"variant": variant, "split_provenance": provenance, "layers": subcircuit_out},
    )
    _save_json(
        cfg.results_dir / f"run1_eval_recovery_{variant}.json",
        {"variant": variant, "split_provenance": provenance, "layers": recovery_out},
    )

    # ---- R1.6: K = 100 % rotation round-trip floor (audit 2026-12-07) ----
    # The floor stored inside run1_sparsity_<variant>.json by the first clean run is exactly 1 by construction (the
    # rotated-basis hook returned its input at K = d_mlp). This stage measures it with the same windows and the same
    # Discovery means as R1.1, in its own file, so a resumed run only has to do this stage.
    if _done("floor") is None:
        logger.info("R1.6: Measuring the K = 100%% rotation round-trip floor (identity and Haar Q, all %d layers)...", num_layers)
        floor_out: Dict[str, Any] = {"variant": variant, "split_provenance": provenance}
        for horizon, d_wins, t_wins, steps in (("step1", disc_wins[:36], all_eval_test_wins, 1),
                                               ("rollout10", disc_wins[:24], list(rollout_test_windows)[:18], 10)):
            stats_h = estimate_discovery_neuron_baselines(model, d_wins, all_layers, device, dtype)  # exact float64 means
            intact_h = evaluate_model_on_windows(model, t_wins, device, dtype, hook_setup_fn=None, rollout_steps=steps)
            floor_out[horizon] = rotation_roundtrip_floor(model, t_wins, all_layers, {l: stats_h[l]["mean"] for l in all_layers},
                                                          intact_h, device, dtype, rollout_steps=steps)
            logger.info("  %s floor: %s", horizon, floor_out[horizon])
        _save_json(cfg.results_dir / f"run1_floor_{variant}.json", floor_out)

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
        ood_test_windows=ood_test_windows,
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
    ood_test_windows: Optional[Sequence[TrajectoryWindow]] = None,
) -> Dict[str, Any]:
    """Run 2: Cross-scale replication (Sparsity, Census selectivity) for one GPhyT scale."""
    logger = setup_run_logger(f"run2_scale_{variant}", cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    all_layers = list(range(num_layers))
    num_params = sum(p.numel() for p in model.parameters())
    eval_test_wins = list(splits["test"]) + (list(ood_test_windows) if ood_test_windows else [])
    provenance = _split_provenance(splits, ood_test_windows)

    sparsity = run_sparsity_and_privileged_basis_suite(
        model=model,
        discovery_windows=splits["discovery"][:24],
        test_windows=eval_test_wins,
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
        "split_provenance": provenance,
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
    train_steps: int = 1200,
    max_train_tokens: int = 32768,
    ood_test_windows: Optional[Sequence[TrajectoryWindow]] = None,
) -> Dict[str, Any]:
    """Run 3: Multi-seed BatchTopK SAE baselines, Goodfire near-copy/unique ablation, & Sparse Linear Probes."""
    logger = setup_run_logger(f"run3_sae_probes_{variant}", cfg.logs_dir)
    live = LiveMetricsWriter(cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    num_layers = len(model.attention_blocks)
    rep_layers = _select_representative_layers(num_layers)
    eval_test_wins = list(splits["test"]) + (list(ood_test_windows) if ood_test_windows else [])
    provenance = _split_provenance(splits, ood_test_windows)

    sae_results: Dict[str, Any] = {}
    probe_results: Dict[str, Any] = {}

    for l in rep_layers:
        logger.info("Run 3 Layer %d: Harvesting Discovery (up to %d tokens) / Val / Held-Out Test activations...", l, max_train_tokens)
        tr_acts, tr_obs = _collect_layer_activations_and_obs(
            model, splits["discovery"], l, device, dtype, max_tokens=max_train_tokens
        )
        va_acts, _ = _collect_layer_activations_and_obs(model, splits["val"], l, device, dtype, max_tokens=8192)
        te_acts, te_obs = _collect_layer_activations_and_obs(model, eval_test_wins, l, device, dtype, max_tokens=8192)

        # Sparse linear probes (Gurnee et al., 2023; Hewitt & Liang, 2019) on this layer.
        probe_results[f"L{l}"] = run_sparse_linear_probes(
            tr_acts.numpy()[:4096],
            tr_obs[:4096],
            te_acts.numpy()[:2048],
            te_obs[:2048],
            alpha=0.05,
        )

        # Multi-seed BatchTopK SAEs (default k=32, 4x expansion, 3 seeds, one calibrated global inference threshold, Bussmann et al. 2024 §3.1).
        seed_audits = []
        for s in seeds:
            ckpt_p = cfg.ckpt_dir / "saes" / f"sae_{variant}_L{l}_exp{expansion}_k32_s{s}_v2.pt"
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
                test_windows=eval_test_wins[:20],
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
                    test_windows=eval_test_wins[:16],
                    device=device,
                    dtype=dtype,
                    test_acts=te_acts,
                    test_obs=te_obs,
                    disc_windows_for_grad=splits["discovery"][:12],
                )
            logger.info(
                "  L%d seed=%d | n_tok=%d val_fvu=%.4f dead=%.1f%% L0=%.1f | near_copy(>0.8)=%.1f%% mass=%.1f%% | full=%.3fx keep_aligned=%.3fx keep_unique=%.3fx",
                l,
                s,
                tr_acts.shape[0],
                tr_meta["final"].get("val_fvu", 0.0),
                100.0 * tr_meta["final"].get("dead_latent_frac", 0.0),
                audit.get("eval_mean_l0", 0.0),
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
                ckpt_p = cfg.ckpt_dir / "saes" / f"sae_{variant}_L{l}_exp{expansion}_k{kv}_sweep_v2.pt"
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
                    test_windows=eval_test_wins[:16],
                    device=device,
                    dtype=dtype,
                )
                k_sweep.append({"k": kv, "train": meta_k["final"], "audit": audit_k})
                del sae_k
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        sae_results[f"L{l}"] = {"seed_runs": seed_audits, "k_sweep": k_sweep}

    out = {
        "variant": variant,
        "dtype": dtype_name,
        "split_provenance": provenance,
        "train_config": {
            "expansion": expansion,
            "train_steps": train_steps,
            "max_train_tokens": max_train_tokens,
            "batch_size": 512,
            "lr": 1e-3,
        },
        "sae": sae_results,
        "sparse_probes": probe_results,
    }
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
    ood_test_windows: Optional[Sequence[TrajectoryWindow]] = None,
) -> Dict[str, Any]:
    """Run 4: Controlled ablations (zero vs mean, GELU sign, matched add vs clamp, pair circuits, boundary-matched impulse)."""
    logger = setup_run_logger(f"run4_ablations_{variant}", cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    all_layers = list(range(len(model.attention_blocks)))
    disc_wins = splits["discovery"][:24]
    test_wins = list(splits["test"]) + (list(ood_test_windows) if ood_test_windows else [])
    provenance = _split_provenance(splits, ood_test_windows)

    # 1. Zero-ablation vs Mean-ablation at Top-5%, Top-10%, & Top-20%.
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

    # 3. Matched Steering Mode Ablation (additive vs clamp evaluated on the EXACT SAME test windows & M=15!).
    ranked_steered = sorted(
        top_steered,
        key=lambda r: (
            int(r.get("criteria", {}).get("passes_all_h6", False)),
            int(r.get("criteria", {}).get("passes_h6_broadcast", False)),
            abs(r.get("vs_random_neurons", {}).get("z_score", 0.0)),
        ),
        reverse=True,
    )
    picked: List[Dict[str, Any]] = []
    seen_obs = set()
    for e in ranked_steered:
        if e["target_observable"] not in seen_obs or len(picked) < 2:
            picked.append(e)
            seen_obs.add(e["target_observable"])
        if len(picked) >= 4:
            break

    id_only_test = [w for w in splits["test"] if w.dataset_name in ("rayleigh_benard", "shear_flow")]
    mode_eval_wins = (id_only_test or splits["test"])[:12]
    needed_layers_r4 = sorted({int(e["layer"]) for e in picked})
    layer_means_r4 = _estimate_layer_neuron_means(model, disc_wins, needed_layers_r4, device, dtype)

    steering_mode_ablations = []
    for entry in picked:
        res_add = validate_steered_neuron(
            model=model,
            test_windows=mode_eval_wins,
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
            steering_mode="add",
            seed=cfg.seed,
            layer_neuron_means=layer_means_r4.get(int(entry["layer"])),
        )
        res_clamp = validate_steered_neuron(
            model=model,
            test_windows=mode_eval_wins,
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
            layer_neuron_means=layer_means_r4.get(int(entry["layer"])),
        )
        steering_mode_ablations.append(
            {
                "layer": entry["layer"],
                "neuron": entry["neuron"],
                "observable": entry["target_observable"],
                "n_matched_windows": len(mode_eval_wins),
                "n_matched_controls": 15,
                "add_shift": res_add["operating_target_shift"],
                "add_mono_rho": res_add["monotonicity_spearman_rho"],
                "add_z_vs_rand": res_add["vs_random_neurons"]["z_score"],
                "clamp_shift": res_clamp["operating_target_shift"],
                "clamp_mono_rho": res_clamp["monotonicity_spearman_rho"],
                "clamp_z_vs_rand": res_clamp["vs_random_neurons"]["z_score"],
            }
        )

    # 4. Single-Neuron vs. Multi-Neuron Coherent Pair Steering & Boundary-Condition-Aware Impulse Rollouts.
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
                for w in mode_eval_wins:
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

    # Impulse (step 1 only) vs Sustained (all 10 steps) steering rollout tested separately on:
    #   (a) wall-bounded `rayleigh_benard` (where impermeable walls physically enforce mean u_y = 0 ->
    #       retaining a uniform u_y shift measures autoregressive Galilean-shift persistence, NOT conservation!),
    #   (b) doubly-periodic `shear_flow` (where net momentum IS physically conserved by periodic BCs!).
    impulse_vs_sustained: Dict[str, Any] = {}
    if picked:
        top0 = picked[0]
        rb_win = next(
            (w for w in test_wins if w.dataset_name == "rayleigh_benard" and w.time_idx > 0),
            next((w for w in test_wins if w.dataset_name == "rayleigh_benard"), test_wins[0]),
        )
        sf_win = next(
            (w for w in test_wins if w.dataset_name == "shear_flow" and w.time_idx > 0),
            next((w for w in test_wins if w.dataset_name == "shear_flow"), None),
        )

        def _run_impulse_on_window(mdl: nn.Module, win_sel: TrajectoryWindow, bc_label: str) -> Dict[str, Any]:
            x0_w = win_sel.x.unsqueeze(0).to(device=device, dtype=dtype)
            rec: Dict[str, Any] = {
                "dataset": win_sel.dataset_name,
                "boundary_condition": bc_label,
                "trajectory_id": int(win_sel.trajectory_id),
                "time_idx": int(win_sel.time_idx),
            }
            with torch.inference_mode():
                for mode_lbl in ("base", "impulse_t1", "sustained_10"):
                    x_ar = x0_w.clone()
                    vals = []
                    for step_i in range(10):
                        with temporary_hooks(mdl) as hm:
                            if mode_lbl == "sustained_10" or (mode_lbl == "impulse_t1" and step_i == 0):
                                hm.intervene_steer_neurons(top0["layer"], [top0["neuron"]], [2.0 * top0["neuron_std"]], mode="add")
                            yn = mdl(x_ar)
                        vals.append(
                            float(compute_global_observable_scalars(yn, last_input_frame=x_ar[:, -1:])[top0["target_observable"]].item())
                        )
                        x_ar = torch.cat([x_ar[:, 1:], yn], dim=1)
                    rec[mode_lbl] = vals
            d1 = rec["impulse_t1"][0] - rec["base"][0]
            d10 = rec["impulse_t1"][-1] - rec["base"][-1]
            rec["impulse_retention_step10_over_step1"] = float(d10 / d1) if abs(d1) > 1e-12 else float("nan")
            return rec

        rb_res = _run_impulse_on_window(model, rb_win, "wall_bounded_impermeable_y")
        by_regime: Dict[str, Any] = {"rayleigh_benard_wall_bc": rb_res}
        if sf_win is not None:
            by_regime["shear_flow_periodic_bc"] = _run_impulse_on_window(model, sf_win, "doubly_periodic")

        impulse_vs_sustained = {
            "neuron": f"L{top0['layer']} N{top0['neuron']} ({top0['target_observable']})",
            "dataset": rb_res["dataset"],
            "boundary_condition": rb_res["boundary_condition"],
            "base": rb_res["base"],
            "impulse_t1": rb_res["impulse_t1"],
            "sustained_10": rb_res["sustained_10"],
            "impulse_retention_step10_over_step1": rb_res["impulse_retention_step10_over_step1"],
            "by_regime": by_regime,
        }

    intact_m = max(intact["nmse_ci"]["mean"], 1e-12)
    out = {
        "variant": variant,
        "split_provenance": provenance,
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


def run4_recovery_finetune(
    cfg: InterpConfig,
    variant: str = "S",
    dtype_name: str = "float32",
    splits: Optional[Dict[str, List[TrajectoryWindow]]] = None,
    rollout_test_windows: Optional[Sequence[TrajectoryWindow]] = None,
    k_fraction: float = 0.10,
    steps: int = 120,
    lr: float = 5e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 4.2 (Reproducible): Sparse-regime Top-K recovery fine-tuning on Discovery trajectories.

    Global context:
        Tests whether brief fine-tuning under active Top-10% MLP mean-ablation
        hooks (Goodfire §2 `Sparsified recovery`) closes the sparse 1-step and
        10-step autoregressive rollout gap on held-out Test trajectories, and
        saves the exact reproducible result to `results/run4_recovery_finetune_{variant}.json`.
    """
    from gphyt_interp.observables import compute_physics_losses
    logger = setup_run_logger(f"run4_recovery_ft_{variant}", cfg.logs_dir)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32

    if splits is None:
        raise ValueError("`splits` must be supplied to run4_recovery_finetune")
    disc_wins = splits["discovery"]
    test_wins = splits["test"]
    roll_wins = list(rollout_test_windows) if rollout_test_windows is not None else test_wins
    provenance = _split_provenance(splits)

    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    all_layers = list(range(len(model.attention_blocks)))
    d_mlp = model.attention_blocks[0].mlp.mlp[0].out_features
    k_keep = max(1, int(round(d_mlp * k_fraction)))

    # 1. Estimate Discovery neuron means strictly on Discovery split (zero test leakage).
    disc_stats = estimate_discovery_neuron_baselines(model, disc_wins[:24], all_layers, device, dtype)

    def _top_k_setup(hm):
        for l in all_layers:
            hm.intervene_topk(l, k_keep, baseline=disc_stats[l]["mean"], complement=False, random_mask=False)

    # 2. Pre-FT intact & Top-10% 1-step and 10-step rollout baselines on Held-Out Test.
    intact_1 = evaluate_model_on_windows(model, test_wins, device, dtype, hook_setup_fn=None, rollout_steps=1)
    pre_ft_1 = evaluate_model_on_windows(model, test_wins, device, dtype, hook_setup_fn=_top_k_setup, rollout_steps=1)
    intact_10 = evaluate_model_on_windows(model, roll_wins, device, dtype, hook_setup_fn=None, rollout_steps=10)
    pre_ft_10 = evaluate_model_on_windows(model, roll_wins, device, dtype, hook_setup_fn=_top_k_setup, rollout_steps=10)

    # 3. Fine-tune under active differentiable Top-K mean-ablation hooks strictly on Discovery windows.
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    train_curve: List[Dict[str, float]] = []

    with temporary_hooks(model) as hm:
        _top_k_setup(hm)
        for step in range(1, steps + 1):
            w = disc_wins[int(rng.integers(0, len(disc_wins)))]
            x = w.x.unsqueeze(0).to(device=device, dtype=dtype)
            y_tgt = w.y[:1].unsqueeze(0).to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            y_hat = model(x)
            loss = compute_physics_losses(y_hat, y_tgt, active_channels=w.active_channels)["mse"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step == 1 or step % 30 == 0 or step == steps:
                train_curve.append({"step": int(step), "mse": float(loss.item())})
                logger.info("  R4.2 FT step %d/%d -> train_mse=%.6f", step, steps, float(loss.item()))

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 4. Post-FT sparse (1-step & 10-step) and dense (1-step) evaluation on Held-Out Test.
    post_ft_1 = evaluate_model_on_windows(model, test_wins, device, dtype, hook_setup_fn=_top_k_setup, rollout_steps=1)
    post_ft_10 = evaluate_model_on_windows(model, roll_wins, device, dtype, hook_setup_fn=_top_k_setup, rollout_steps=10)
    post_ft_dense_1 = evaluate_model_on_windows(model, test_wins, device, dtype, hook_setup_fn=None, rollout_steps=1)

    i1 = max(intact_1["nmse_ci"]["mean"], 1e-12)
    i10 = max(intact_10["nmse_ci"]["mean"], 1e-12)
    out = {
        "variant": variant,
        "dtype": dtype_name,
        "split_provenance": provenance,
        "k_fraction": float(k_fraction),
        "steps": int(steps),
        "lr": float(lr),
        "seed": int(seed),
        "intact_step1_nmse": intact_1["nmse_ci"],
        "pre_ft_top10_step1_nmse": pre_ft_1["nmse_ci"],
        "pre_ft_top10_step1_ratio": float(pre_ft_1["nmse_ci"]["mean"] / i1),
        "post_ft_top10_step1_nmse": post_ft_1["nmse_ci"],
        "post_ft_top10_step1_ratio": float(post_ft_1["nmse_ci"]["mean"] / i1),
        "intact_rollout10_nmse": intact_10["nmse_ci"],
        "pre_ft_top10_rollout10_nmse": pre_ft_10["nmse_ci"],
        "pre_ft_top10_rollout10_ratio": float(pre_ft_10["nmse_ci"]["mean"] / i10),
        "post_ft_top10_rollout10_nmse": post_ft_10["nmse_ci"],
        "post_ft_top10_rollout10_ratio": float(post_ft_10["nmse_ci"]["mean"] / i10),
        "post_ft_dense_step1_ratio": float(post_ft_dense_1["nmse_ci"]["mean"] / i1),
        "train_curve": train_curve,
    }
    # Seed 42 keeps the original filename; extra audit seeds (43, 44) get a suffix so nothing is overwritten.
    _save_json(cfg.results_dir / f"run4_recovery_finetune_{variant}{'' if seed == 42 else f'_seed{seed}'}.json", out)
    logger.info(
        "Run 4.2 recovery FT (%s) complete: 1-step %.3fx -> %.3fx | 10-step %.3fx -> %.3fx",
        variant,
        out["pre_ft_top10_step1_ratio"],
        out["post_ft_top10_step1_ratio"],
        out["pre_ft_top10_rollout10_ratio"],
        out["post_ft_top10_rollout10_ratio"],
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
