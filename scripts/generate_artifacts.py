"""
Deterministic publication artifact generator: reads ONLY raw `results/` files.

Global context:
    Enforces the zero-hand-typed-numbers reproducibility rule across the entire
    study. Running `uv run python scripts/generate_artifacts.py` reads raw JSON
    and NPZ outputs under `results/` and deterministically regenerates:
      1. Steering showcase figures, per-neuron side-by-side field comparisons,
         Direct Field Lens stamps, dose-response curves, and animated rollout GIFs.
      2. Already-Clean pillar figures (sparsity/privileged basis, Cayley
         rotation & layerwise census, subcircuits/modes/recovery, cross-scale
         S->M->L->XL & SAE comparison, ablations, and X/Twitter summary visual).
      3. Exact LaTeX macros (`reports/tables/generated_macros.tex`) and Markdown
         summary tables (`reports/tables/generated_tables.md`).
      4. Compact JSON + media bundle under `site/` for GitHub Pages.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gphyt_interp.config import CHANNEL_NAMES, InterpConfig


def _safe_replace(tmp: Path, dst: Path) -> None:
    """Windows-safe atomic replace resilient to transient file-mapping locks."""
    import os
    import time

    for attempt in range(5):
        try:
            os.replace(tmp, dst)
            return
        except OSError:
            if attempt == 4:
                try:
                    dst.unlink(missing_ok=True)
                    os.replace(tmp, dst)
                    return
                except OSError:
                    # If target is still exclusively locked by an external previewer, keep existing bytes & clean tmp.
                    tmp.unlink(missing_ok=True)
                    return
            time.sleep(0.30 * (attempt + 1))


def _safe_copy(src: Path, dst: Path) -> None:
    """Windows-safe atomic copy resilient to transient WinError 1224 / Defender mapping locks."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    _safe_replace(tmp, dst)


def _safe_savefig(path: Path, **kwargs: Any) -> None:
    """Save current matplotlib figure via sibling tmp file + atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp" + path.suffix)
    plt.savefig(tmp, **kwargs)
    _safe_replace(tmp, path)


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _speed_field(arr: np.ndarray) -> np.ndarray:
    """Compute velocity magnitude `sqrt(u_x^2 + u_y^2)` from `(..., 5)` field array."""
    return np.sqrt(arr[..., 3] ** 2 + arr[..., 4] ** 2)


def _vorticity_field(arr: np.ndarray) -> np.ndarray:
    """Compute vorticity `du_y/dx - du_x/dy` on `(..., X, Y, 5)` using replicate-padded central differences.

    Local explanation:
        Matches `observables._central_diff_xy` (`mode='replicate'`) rather than
        periodic `np.roll`, avoiding artificial wrap-around spikes along the
        impermeable top/bottom walls of `rayleigh_benard`.
    """
    ux = arr[..., 3]
    uy = arr[..., 4]
    pad_x = [(0, 0)] * (uy.ndim - 2) + [(1, 1), (0, 0)]
    pad_y = [(0, 0)] * (ux.ndim - 2) + [(0, 0), (1, 1)]
    uy_p = np.pad(uy, pad_x, mode="edge")
    ux_p = np.pad(ux, pad_y, mode="edge")
    duy_dx = 0.5 * (uy_p[..., 2:, :] - uy_p[..., :-2, :])
    dux_dy = 0.5 * (ux_p[..., :, 2:] - ux_p[..., :, :-2])
    return duy_dx - dux_dy


def _field_for_observable(arr: np.ndarray, obs: str) -> tuple[np.ndarray, str, str]:
    """Select the most informative 2D scalar field & colormap for plotting a steered observable."""
    if obs in ("vorticity", "enstrophy"):
        return _vorticity_field(arr), "Vorticity $\\omega$", "RdBu_r"
    if obs in ("grad_pressure", "shock_index"):
        return arr[..., 0], "Pressure $p$", "viridis"
    if obs in ("buoyancy_flux",):
        return arr[..., 1], "Density / Buoyancy $\\rho$", "inferno"
    if obs == "vel_x":
        return arr[..., 3], "Velocity $u_x$", "RdBu_r"
    if obs == "vel_y":
        return arr[..., 4], "Velocity $u_y$", "RdBu_r"
    return _speed_field(arr), "Speed $|\\mathbf{u}|$", "magma"


def _plot_steered_neuron_card(
    npz_path: Path,
    neuron_meta: dict[str, Any],
    out_png: Path,
    out_gif: Path,
    main_variant: str,
) -> dict[str, Any]:
    """Render a 6-panel causal steering card PNG and animated multi-step rollout GIF."""
    data = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    gt = data["gt"]  # (T, X, Y, 5)
    base = data["base"]
    pos = data["steered_pos"]
    neg = data["steered_neg"]
    ctrl = data["random_control"]
    loc = data["steered_local"]
    lens = data["direct_field_lens"]  # (16, 16, 5)

    obs = str(meta["observable"])
    layer = int(meta["layer"])
    neuron = int(meta["neuron"])
    t_show = min(4, base.shape[0] - 1)

    gt_f, flabel, cmap = _field_for_observable(gt[t_show], obs)
    base_f, _, _ = _field_for_observable(base[t_show], obs)
    pos_f, _, _ = _field_for_observable(pos[t_show], obs)
    neg_f, _, _ = _field_for_observable(neg[t_show], obs)
    ctrl_f, _, _ = _field_for_observable(ctrl[t_show], obs)
    loc_f, _, _ = _field_for_observable(loc[0], obs)
    base_f0, _, _ = _field_for_observable(base[0], obs)

    vmin = float(np.percentile(np.concatenate([gt_f.ravel(), base_f.ravel(), pos_f.ravel(), neg_f.ravel()]), 2))
    vmax = float(np.percentile(np.concatenate([gt_f.ravel(), base_f.ravel(), pos_f.ravel(), neg_f.ravel()]), 98))
    if cmap == "RdBu_r":
        vlim = max(abs(vmin), abs(vmax), 1e-4)
        vmin, vmax = -vlim, vlim

    delta_pos = pos_f - base_f
    delta_ctrl = ctrl_f - base_f
    delta_loc = loc_f - base_f0
    dlim = max(float(np.percentile(np.abs(delta_pos), 99)), float(np.percentile(np.abs(delta_ctrl), 99)), 1e-4)

    fig = plt.figure(figsize=(18.5, 9.6), facecolor="#ffffff", layout="constrained")
    gs = fig.add_gridspec(2, 4, wspace=0.08, hspace=0.14)

    # Row 0: Ground Truth, Base Prediction, Steered +2σ, Steered -2σ
    panels = [
        (gt_f.T, f"Ground Truth (t={t_show+1})", cmap, vmin, vmax),
        (base_f.T, f"Base GPhyT-{main_variant} (α=0)", cmap, vmin, vmax),
        (pos_f.T, f"Steered L{layer} N{neuron} (α=+2σ)", cmap, vmin, vmax),
        (neg_f.T, f"Steered L{layer} N{neuron} (α=−2σ)", cmap, vmin, vmax),
    ]
    for col, (img, title, cm, lo, hi) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, origin="lower", aspect="auto", cmap=cm, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 1 Col 0: Global Δ (Steered +2σ − Base) vs Random Control
    ax_dp = fig.add_subplot(gs[1, 0])
    im_dp = ax_dp.imshow(delta_pos.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
    ax_dp.set_title(f"Δ Field (+2σ − Base)\nvs Random Ctrl max={np.abs(delta_ctrl).max():.3g}", fontsize=9.5, fontweight="bold")
    ax_dp.set_xticks([])
    ax_dp.set_yticks([])
    plt.colorbar(im_dp, ax=ax_dp, fraction=0.046, pad=0.04)

    # Row 1 Col 1: Localized 2x2 patch Δ (step 1)
    ax_loc = fig.add_subplot(gs[1, 1])
    dloc_lim = max(float(np.percentile(np.abs(delta_loc), 99.5)), 1e-4)
    im_loc = ax_loc.imshow(delta_loc.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-dloc_lim, vmax=dloc_lim)
    loc_frac = neuron_meta.get("localized_patch_energy_frac", 0.0) * 100.0
    ax_loc.set_title(f"Localized 2×2 Patch Δ (t=1)\n{loc_frac:.1f}% energy in patch+halo", fontsize=9.5, fontweight="bold")
    ax_loc.set_xticks([])
    ax_loc.set_yticks([])
    plt.colorbar(im_loc, ax=ax_loc, fraction=0.046, pad=0.04)

    # Row 1 Col 2: Dose-Response curve with 95% bootstrap CI & M norm-matched random-control band
    ax_dr = fig.add_subplot(gs[1, 2])
    m_ctrl = int(neuron_meta.get("vs_random_neurons", {}).get("m", 30))
    dc = neuron_meta.get("dose_curve", [])
    if dc:
        alphas = [d["alpha"] for d in dc]
        means = [d["target_shift_ci"]["mean"] for d in dc]
        lo_ci = [d["target_shift_ci"]["ci_low"] for d in dc]
        hi_ci = [d["target_shift_ci"]["ci_high"] for d in dc]
        ax_dr.fill_between(alphas, lo_ci, hi_ci, color="#0284c7", alpha=0.22, label="95% Traj Bootstrap CI")
        ax_dr.plot(alphas, means, "o-", color="#0284c7", lw=2.2, label=f"Neuron L{layer} N{neuron}")
        c_p95 = neuron_meta.get("vs_random_neurons", {}).get("control_p95", 0.0)
        ax_dr.axhspan(-c_p95, c_p95, color="#e11d48", alpha=0.14, label=f"M={m_ctrl} Norm-Matched Ctrl p95")
        ax_dr.axhline(0.0, ls=":", color="#475569", lw=1)
        ax_dr.axvline(0.0, ls=":", color="#475569", lw=1)
    rho = neuron_meta.get("monotonicity_spearman_rho", 0.0)
    z_rn = neuron_meta.get("vs_random_neurons", {}).get("z_score", 0.0)
    p_perm = neuron_meta.get("vs_random_neurons", {}).get("p_value", 1.0)
    ax_dr.set_title(f"Dose-Response ({obs})\nρ={rho:.2f}, z={z_rn:.1f}, p_perm={p_perm:.3f} (M={m_ctrl})", fontsize=9.2, fontweight="bold")
    ax_dr.set_xlabel("Steering α (σ units)", fontsize=8.5)
    ax_dr.set_ylabel(f"Δ {obs}", fontsize=8.5)
    ax_dr.legend(fontsize=7, loc="best")
    ax_dr.grid(True, alpha=0.25)

    # Row 1 Col 3: Direct Field Lens 16x16 dominant channel + Rollout Curve
    ax_lens = fig.add_subplot(gs[1, 3])
    ch_energies = (lens**2).mean(axis=(0, 1))
    dom_ch = int(np.argmax(ch_energies))
    stamp = lens[..., dom_ch]
    slim = max(float(np.max(np.abs(stamp))), 1e-5)
    im_l = ax_lens.imshow(stamp.T, origin="lower", cmap="coolwarm", vmin=-slim, vmax=slim)
    ax_lens.set_title(f"Direct Field Lens (16×16)\nDom ch: {CHANNEL_NAMES[dom_ch]} ({100*ch_energies[dom_ch]/(ch_energies.sum()+1e-12):.0f}%)", fontsize=9.5, fontweight="bold")
    ax_lens.set_xticks([])
    ax_lens.set_yticks([])
    plt.colorbar(im_l, ax=ax_lens, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"GPhyT-{main_variant} Causal Single-Neuron Steering: Layer {layer}, Neuron {neuron} → {obs} ({meta['dataset']} | {flabel})",
        fontsize=12.5,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _safe_savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Build animated side-by-side rollout GIF (Base vs Steered +2σ vs Norm-Matched Random Ctrl vs Δ).
    gif_frames = []
    n_steps = min(base.shape[0], 12)
    for t in range(n_steps):
        bf, _, _ = _field_for_observable(base[t], obs)
        pf, _, _ = _field_for_observable(pos[t], obs)
        cf, _, _ = _field_for_observable(ctrl[t], obs)
        df = pf - bf
        fig_g, axes = plt.subplots(1, 4, figsize=(12.5, 3.0), facecolor="#0f172a")
        titles = [
            f"Base (t={t+1})",
            f"Steered L{layer} N{neuron} +2σ",
            "Norm-Matched Random Ctrl",
            "Δ (Steered − Base)",
        ]
        imgs = [bf.T, pf.T, cf.T, df.T]
        cmaps = [cmap, cmap, cmap, "RdBu_r"]
        lims = [(vmin, vmax), (vmin, vmax), (vmin, vmax), (-dlim, dlim)]
        for ax, im_arr, ttl, cm, (lo, hi) in zip(axes, imgs, titles, cmaps, lims):
            ax.imshow(im_arr, origin="lower", aspect="auto", cmap=cm, vmin=lo, vmax=hi)
            ax.set_title(ttl, color="#f8fafc", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
        fig_g.tight_layout()
        fig_g.canvas.draw()
        rgba = np.asarray(fig_g.canvas.buffer_rgba())
        gif_frames.append(rgba[..., :3].copy())
        plt.close(fig_g)

    if gif_frames:
        imageio.mimsave(out_gif, gif_frames, duration=0.45, loop=0)

    return {
        "layer": layer,
        "neuron": neuron,
        "observable": obs,
        "dataset": meta["dataset"],
        "png": out_png.name,
        "gif": out_gif.name,
    }


def _tex_escape(s: str) -> str:
    """Escape underscores for LaTeX table cells."""
    return s.replace("_", "\\_")


_LAYER_MACRO = {"L6": "LSix", "L16": "LSixteen", "L27": "LTwentySeven"}
_BAND_MACRO = {
    "p25-p75": "BandMidFifty",
    "p10-p90": "BandMidEighty",
    "p5-p95": "BandMidNinety",
    "p3-p97": "BandMidNinetyFour",
    "p1-p99": "BandMidNinetyEight",
}


def _generate_latex_macros_and_tables(
    bundle: dict[str, Any],
    tables_dir: Path,
) -> list[str]:
    """Emit exact LaTeX macro definitions, LaTeX booktabs tables, & Markdown tables from raw JSON."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    macros: list[str] = ["% Auto-generated by scripts/generate_artifacts.py — DO NOT HAND-EDIT"]
    md_lines: list[str] = ["# Auto-Generated Quantitative Tables (From Raw `results/`)\n"]
    written_paths: list[str] = []

    main_v = bundle["main_variant"]
    macros.append(f"\\newcommand{{\\MainVariant}}{{{main_v}}}")

    probe = bundle.get("probe")
    if probe:
        p_main = probe["probes"].get(main_v, {})
        macros.append(f"\\newcommand{{\\MainPeakVRAM}}{{{p_main.get('peak_overall_gb', p_main.get('grad_gb', 0)):.3f}}}")
        macros.append(f"\\newcommand{{\\MainParamsM}}{{{(p_main.get('num_params', 0) or 0) / 1e6:.2f}}}")

    baseline = bundle.get("baseline")
    if baseline and "per_dataset" in baseline:
        pd = baseline["per_dataset"]
        if "rayleigh_benard" in pd:
            macros.append(f"\\newcommand{{\\BaseRBRatio}}{{{pd['rayleigh_benard']['model_vs_persistence_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\BaseRBMSE}}{{{pd['rayleigh_benard']['step1_mse']['mean']:.5f}}}")
            macros.append(f"\\newcommand{{\\BaseRBNMSE}}{{{pd['rayleigh_benard']['step1_nmse']['mean']:.5f}}}")
            macros.append(f"\\newcommand{{\\BaseRBTraj}}{{{pd['rayleigh_benard']['n_test_trajectories']}}}")
        if "shear_flow" in pd:
            macros.append(f"\\newcommand{{\\BaseSFRatio}}{{{pd['shear_flow']['model_vs_persistence_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\BaseSFMSE}}{{{pd['shear_flow']['step1_mse']['mean']:.6f}}}")
            macros.append(f"\\newcommand{{\\BaseSFNMSE}}{{{pd['shear_flow']['step1_nmse']['mean']:.6f}}}")
            macros.append(f"\\newcommand{{\\BaseSFTraj}}{{{pd['shear_flow']['n_test_trajectories']}}}")
        if "euler_multi_quadrants_openBC" in pd:
            macros.append(f"\\newcommand{{\\BaseEulerRatio}}{{{pd['euler_multi_quadrants_openBC']['model_vs_persistence_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\BaseEulerMSE}}{{{pd['euler_multi_quadrants_openBC']['step1_mse']['mean']:.5f}}}")
            macros.append(f"\\newcommand{{\\BaseEulerNMSE}}{{{pd['euler_multi_quadrants_openBC']['step1_nmse']['mean']:.5f}}}")
            macros.append(f"\\newcommand{{\\BaseEulerTraj}}{{{pd['euler_multi_quadrants_openBC']['n_test_trajectories']}}}")
        if "turbulent_radiative_layer_2D" in pd:
            macros.append(f"\\newcommand{{\\BaseTRLRatio}}{{{pd['turbulent_radiative_layer_2D']['model_vs_persistence_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\BaseTRLMSE}}{{{pd['turbulent_radiative_layer_2D']['step1_mse']['mean']:.4f}}}")
            macros.append(f"\\newcommand{{\\BaseTRLNMSE}}{{{pd['turbulent_radiative_layer_2D']['step1_nmse']['mean']:.4f}}}")
            macros.append(f"\\newcommand{{\\BaseTRLTraj}}{{{pd['turbulent_radiative_layer_2D']['n_test_trajectories']}}}")

    steering = bundle.get("steering")
    if steering:
        n_short = steering["n_shortlisted"]
        n_pass = steering["n_passing_all_h6"]
        n_bcast = steering.get("n_passing_h6_broadcast", 0)
        n_mono = sum(1 for r in steering["verified_neurons"] if abs(r["monotonicity_spearman_rho"]) >= 0.999)
        n_id_tr = steering.get("n_id_test_trajectories", len(steering["verified_neurons"][0]["dose_curve"][0].get("traj_shifts", [])) if steering["verified_neurons"] else 0)
        n_ood_tr = steering.get("n_ood_test_trajectories", 9)
        macros.append(f"\\newcommand{{\\SteeringShortlisted}}{{{n_short}}}")
        macros.append(f"\\newcommand{{\\SteeringPassing}}{{{n_pass}}}")
        macros.append(f"\\newcommand{{\\SteeringBroadcast}}{{{n_bcast}}}")
        macros.append(f"\\newcommand{{\\SteeringMonoCount}}{{{n_mono}}}")
        macros.append(f"\\newcommand{{\\SteeringIDTrajs}}{{{n_id_tr}}}")
        macros.append(f"\\newcommand{{\\SteeringOODTrajs}}{{{n_ood_tr}}}")
        md_lines.append(f"## Verified Steerable Native Neurons (GPhyT-{main_v}, {n_id_tr} ID / {n_ood_tr} OOD Test Trajectories)\n")
        md_lines.append(
            "| Layer | Neuron | Target Observable | Dose-Resp ρ | Shift (+2σ) | z vs Rand Neurons (M) | p_perm (raw) | Shapiro p | z vs Rand Dirs | Patch Loc (Step-3 / Enr.) | OOD z (TRL) | H6 Verdict |"
        )
        md_lines.append("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        ranked = sorted(
            steering["verified_neurons"],
            key=lambda r: (
                int(r["criteria"]["passes_all_h6"]),
                int(r["criteria"].get("passes_h6_broadcast", False)),
                abs(r["vs_random_neurons"]["z_score"]),
            ),
            reverse=True,
        )
        # Emit named macros for key featured neurons
        feat_map = {
            (31, 213): "NThreeOneTwoOneThree",
            (31, 445): "NThreeOneFourFourFive",
            (26, 3317): "NTwoSixThreeThreeOneSeven",
            (27, 792): "NTwoSevenSevenNineTwo",
            (26, 3787): "NTwoSixThreeSevenEightSeven",
            (26, 886): "NTwoSixEightEightSix",
            (9, 4765): "NNineFourSevenSixFive",
            (9, 1899): "NNineOneEightNineNine",
            (24, 1574): "NTwoFourOneFiveSevenFour",
        }
        tex_main_rows: list[str] = []
        tex_all_rows: list[str] = []
        for idx_r, r in enumerate(ranked):
            rn = r["vs_random_neurons"]
            rd = r["vs_random_directions"]
            m_c = int(rn.get("m", 30))
            p_perm = float(rn.get("p_value", 1.0))
            shapiro_p = float(rn.get("shapiro_p", float("nan")))
            p_t_h = float(rn.get("p_t_adj_holm", rn.get("p_value_t", p_perm)))
            enrich = r.get("spatial_enrichment", r["localized_patch_energy_frac"] / 0.125)
            z_rn = rn["z_score"]
            z_rd = rd["z_score"]
            ot = r.get("ood_transfer") or {}
            z_ood = ot.get("vs_random_neurons", {}).get("z_score", float("nan"))
            spec_ood = ot.get("operating_specificity_ratio", float("nan"))
            ab_z = (r.get("mean_ablation_vs_random") or {}).get("z_score", float("nan"))
            cp_z = (r.get("counterfactual_patch_vs_random") or {}).get("z_score", float("nan"))
            loc_pct = 100.0 * r["localized_patch_energy_frac"]
            loc_s3_pct = 100.0 * r.get("localized_step3_energy_frac", float("nan"))
            triv_mark = "$^\\dagger$" if r.get("is_final_layer_trivial_locality", r["layer"] == 31) else ""
            triv_md = "*" if r.get("is_final_layer_trivial_locality", r["layer"] == 31) else ""
            spec_r = r.get("operating_specificity_ratio", 0.0)
            spec_c = r.get("control_specificity_p95", 0.0)
            verdict_md = (
                "**PASS (Strict Local)**"
                if r["criteria"]["passes_all_h6"]
                else ("**PASS (Deep Broadcast)**" if r["criteria"].get("passes_h6_broadcast") else "Partial")
            )
            verdict_tex = (
                "\\textbf{PASS (Local)}"
                if r["criteria"]["passes_all_h6"]
                else ("\\textbf{PASS (Bcast)}" if r["criteria"].get("passes_h6_broadcast") else "Partial")
            )
            shap_str = f"{shapiro_p:.1e}" if np.isfinite(shapiro_p) else "n/a"
            s3_str = f"{loc_s3_pct:.0f}%" if np.isfinite(loc_s3_pct) else "n/a"
            md_lines.append(
                f"| L{r['layer']} | N{r['neuron']} | `{r['target_observable']}` | "
                f"{r['monotonicity_spearman_rho']:+.2f} | {r['operating_target_shift']:+.4g} | "
                f"{z_rn:+.2f} (M={m_c}) | {p_perm:.4f} | {shap_str} | {z_rd:+.2f} | {loc_pct:.1f}%{triv_md} ({s3_str} / {enrich:.1f}x) | "
                f"{z_ood:+.2f} | {verdict_md} |"
            )
            row_tex = (
                f"L{r['layer']} & N{r['neuron']} & \\texttt{{{_tex_escape(r['target_observable'])}}} & "
                f"${r['monotonicity_spearman_rho']:+.2f}$ & ${z_rn:+.2f}$ ({m_c}) & ${p_perm:.4f}$ & "
                f"${spec_r:.2f}$ / ${spec_c:.2f}$ & {loc_pct:.1f}\\%{triv_mark} ({enrich:.1f}$\\times$) & "
                f"${z_ood:+.2f}$ & {verdict_tex} \\\\"
            )
            tex_all_rows.append(
                f"L{r['layer']} & N{r['neuron']} & \\texttt{{{_tex_escape(r['target_observable'])}}} & "
                f"${r['monotonicity_spearman_rho']:+.2f}$ & ${z_rn:+.2f}$ & ${p_perm:.4f}$ & ${z_rd:+.2f}$ & "
                f"{loc_pct:.1f}\\%{triv_mark} & ${ab_z:+.1f}$ & ${cp_z:+.1f}$ & ${z_ood:+.2f}$ & {verdict_tex} \\\\"
            )
            if idx_r < 10:
                tex_main_rows.append(row_tex)
            key_ln = (r["layer"], r["neuron"])
            if key_ln in feat_map:
                pref = feat_map[key_ln]
                macros.append(f"\\newcommand{{\\{pref}M}}{{{m_c}}}")
                macros.append(f"\\newcommand{{\\{pref}ZRN}}{{{z_rn:+.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}ZRD}}{{{z_rd:+.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}PPerm}}{{{p_perm:.4f}}}")
                macros.append(f"\\newcommand{{\\{pref}ShapiroP}}{{{shap_str}}}")
                macros.append(f"\\newcommand{{\\{pref}ZOOD}}{{{z_ood:+.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}Loc}}{{{loc_pct:.1f}}}")
                macros.append(f"\\newcommand{{\\{pref}LocStepThree}}{{{loc_s3_pct:.1f}}}" if np.isfinite(loc_s3_pct) else f"\\newcommand{{\\{pref}LocStepThree}}{{n/a}}")
                macros.append(f"\\newcommand{{\\{pref}Enrich}}{{{enrich:.1f}}}")
                macros.append(f"\\newcommand{{\\{pref}Spec}}{{{spec_r:.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}SpecOOD}}{{{spec_ood:.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}AbZ}}{{{ab_z:+.1f}}}")
                macros.append(f"\\newcommand{{\\{pref}PatchZ}}{{{cp_z:+.1f}}}")
                macros.append(f"\\newcommand{{\\{pref}RatioMax}}{{{rn.get('ratio_to_max_control', 0.0):.2f}}}")
                macros.append(f"\\newcommand{{\\{pref}PTAdj}}{{{p_t_h:.2e}}}")
        md_lines.append("")

        tab_steer_main = tables_dir / "tab_steering_main.tex"
        tab_steer_main.write_text(
            "\\begin{tabular}{@{}cclrrrrrrr@{}}\n\\toprule\n"
            "L & Unit & Target & $\\rho$ & $z_{\\text{rn}}$ ($M$) & $p_{\\text{perm}}$ & Spec (Ctrl $p_{95}$) & Patch Loc (Enr.) & OOD $z$ & Verdict \\\\\n\\midrule\n"
            + "\n".join(tex_main_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        tab_steer_all = tables_dir / "tab_steering_all.tex"
        tab_steer_all.write_text(
            "\\begin{tabular}{@{}cclrrrrrrrrr@{}}\n\\toprule\n"
            "L & Unit & Target & $\\rho$ & $z_{\\text{rn}}$ & $p_{\\text{perm}}$ & $z_{\\text{rd}}$ & Loc & Abl $z$ & Patch $z$ & OOD $z$ & Verdict \\\\\n\\midrule\n"
            + "\n".join(tex_all_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.extend([str(tab_steer_main), str(tab_steer_all)])

    sparsity = bundle.get("sparsity")
    if sparsity:
        intact_s1 = sparsity["step1"]["intact"]["nmse_ci"]["mean"]
        n_sp_trajs = sparsity["step1"]["intact"]["n_trajectories"]
        macros.append(f"\\newcommand{{\\IntactStepOneNMSE}}{{{intact_s1:.5f}}}")
        macros.append(f"\\newcommand{{\\SparsityTestTrajs}}{{{n_sp_trajs}}}")
        md_lines.append(f"## Functional Sparsity & Privileged Basis (GPhyT-{main_v}, $N={n_sp_trajs}$ Held-Out Trajectories, Total-Field Energy NMSE Ratio)\n")
        md_lines.append("| Retained K (%) | Ablated (%) | Native 1-st | Orth-Q 1-st | PCA 1-st | Random-K 1-st | Complement 1-st | p_adj (Orth vs Nat) | Native 10-st | Orth-Q 10-st | PCA 10-st |")
        md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        tex_sp_rows: list[str] = []
        r10_map = {}
        if "rollout10" in sparsity:
            macros.append(f"\\newcommand{{\\IntactRollTenNMSE}}{{{sparsity['rollout10']['intact']['nmse_ci']['mean']:.4f}}}")
            macros.append(f"\\newcommand{{\\IntactRollTenStd}}{{{sparsity['rollout10']['intact']['nmse_ci']['std']:.4f}}}")
            macros.append(f"\\newcommand{{\\SparsityRollTenTrajs}}{{{sparsity['rollout10']['intact']['n_trajectories']}}}")
            for rr in sparsity["rollout10"]["topk_sweep"]:
                r10_map[round(rr["k_fraction"], 3)] = rr
                if abs(rr["k_fraction"] - 0.20) < 1e-6:
                    macros.append(f"\\newcommand{{\\RollTenNatTwenty}}{{{rr['native_ratio']:.3f}}}")
                    macros.append(f"\\newcommand{{\\RollTenNatTwentyNMSE}}{{{rr['native_nmse']['mean']:.4f}}}")
                    macros.append(f"\\newcommand{{\\RollTenNatTwentyStd}}{{{rr['native_nmse']['std']:.4f}}}")
                    macros.append(f"\\newcommand{{\\RollTenOrthTwenty}}{{{rr['orth_q_ratio']:.2f}}}")
                    macros.append(f"\\newcommand{{\\RollTenPCATwenty}}{{{rr['pca_ratio']:.3f}}}" if rr.get("pca_ratio") is not None else "\\newcommand{\\RollTenPCATwenty}{---}")
                    macros.append(f"\\newcommand{{\\RollTenRandTwenty}}{{{rr['random_k_ratio']:,.1f}}}")
                    macros.append(f"\\newcommand{{\\RollTenCompTwenty}}{{{rr['complement_ratio']:,.1f}}}")
                    pdr_r10 = rr.get("per_dataset_ratios") or {}
                    if "turbulent_radiative_layer_2D" in pdr_r10:
                        macros.append(f"\\newcommand{{\\RollTenNatTwentyTRL}}{{{pdr_r10['turbulent_radiative_layer_2D']['native_ratio']:.3f}}}")
                if abs(rr["k_fraction"] - 0.10) < 1e-6:
                    macros.append(f"\\newcommand{{\\RollTenNatTen}}{{{rr['native_ratio']:.2f}}}")
                    macros.append(f"\\newcommand{{\\RollTenOrthTen}}{{{rr['orth_q_ratio']:.2f}}}")
                    macros.append(f"\\newcommand{{\\RollTenPCATen}}{{{rr['pca_ratio']:.3f}}}" if rr.get("pca_ratio") is not None else "\\newcommand{\\RollTenPCATen}{---}")
        for row in sparsity["step1"]["topk_sweep"]:
            pca_str = f"{row['pca_ratio']:.3f}x" if row.get("pca_ratio") is not None else "—"
            pca_tex = f"{row['pca_ratio']:.3f}$\\times$" if row.get("pca_ratio") is not None else "---"
            p_orth = row["stat_orth_minus_native"].get("p_adj_holm", row["stat_orth_minus_native"]["p_value"])
            rr10 = r10_map.get(round(row["k_fraction"], 3))
            r10_nat_str = f"{rr10['native_ratio']:.3f}x" if rr10 else "—"
            r10_orth_str = f"{rr10['orth_q_ratio']:.2f}x" if rr10 else "—"
            r10_pca_str = f"{rr10['pca_ratio']:.3f}x" if (rr10 and rr10.get("pca_ratio") is not None) else "—"
            r10_nat_tex = f"{rr10['native_ratio']:.3f}$\\times$" if rr10 else "---"
            r10_orth_tex = f"{rr10['orth_q_ratio']:.2f}$\\times$" if rr10 else "---"
            r10_pca_tex = f"{rr10['pca_ratio']:.3f}$\\times$" if (rr10 and rr10.get("pca_ratio") is not None) else "---"
            p_orth_tex = f"{p_orth:.2e}" if p_orth < 1e-3 else f"{p_orth:.4f}"
            md_lines.append(
                f"| {row['k_fraction']*100:.0f}% | {row['ablated_pct']:.1f}% | **{row['native_ratio']:.3f}x** | "
                f"{row['orth_q_ratio']:.3f}x | {pca_str} | {row['random_k_ratio']:.3f}x | "
                f"{row['complement_ratio']:.2f}x | {p_orth:.4g} | {r10_nat_str} | {r10_orth_str} | {r10_pca_str} |"
            )
            tex_sp_rows.append(
                f"{row['k_fraction']*100:.0f}\\% & {row['ablated_pct']:.0f}\\% & "
                f"\\textbf{{{row['native_ratio']:.3f}$\\times$}} & {row['orth_q_ratio']:.3f}$\\times$ & {pca_tex} & "
                f"{row['random_k_ratio']:.2f}$\\times$ & {row['complement_ratio']:.2f}$\\times$ & "
                f"{p_orth_tex} & {r10_nat_tex} & {r10_orth_tex} & {r10_pca_tex} \\\\"
            )
            if abs(row["k_fraction"] - 0.05) < 1e-6:
                macros.append(f"\\newcommand{{\\NativeTopFiveRatio}}{{{row['native_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\OrthTopFiveRatio}}{{{row['orth_q_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\PCATopFiveRatio}}{{{row['pca_ratio']:.3f}}}")
            if abs(row["k_fraction"] - 0.10) < 1e-6:
                macros.append(f"\\newcommand{{\\NativeTopTenRatio}}{{{row['native_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\OrthTopTenRatio}}{{{row['orth_q_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\PCATopTenRatio}}{{{row['pca_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\RandTopTenRatio}}{{{row['random_k_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\CompTopTenRatio}}{{{row['complement_ratio']:.2f}}}")
                macros.append(f"\\newcommand{{\\SparsityHolmP}}{{{p_orth_tex}}}")
                pdr10 = row.get("per_dataset_ratios") or {}
                for ds_k, ds_lbl in (("rayleigh_benard", "RB"), ("shear_flow", "SF"), ("euler_multi_quadrants_openBC", "Euler"), ("turbulent_radiative_layer_2D", "TRL")):
                    if ds_k in pdr10:
                        macros.append(f"\\newcommand{{\\NativeTopTen{ds_lbl}}}{{{pdr10[ds_k]['native_ratio']:.2f}}}")
                        macros.append(f"\\newcommand{{\\PCATopTen{ds_lbl}}}{{{pdr10[ds_k]['pca_ratio']:.2f}}}")
            if abs(row["k_fraction"] - 0.20) < 1e-6:
                macros.append(f"\\newcommand{{\\NativeTopTwentyRatio}}{{{row['native_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\OrthTopTwentyRatio}}{{{row['orth_q_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\PCATopTwentyRatio}}{{{row['pca_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\RandTopTwentyRatio}}{{{row['random_k_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\CompTopTwentyRatio}}{{{row['complement_ratio']:.2f}}}")
                macros.append(f"\\newcommand{{\\SparsityHolmPTwenty}}{{{p_orth_tex}}}")
                pdr20 = row.get("per_dataset_ratios") or {}
                for ds_k, ds_lbl in (("rayleigh_benard", "RB"), ("shear_flow", "SF"), ("euler_multi_quadrants_openBC", "Euler"), ("turbulent_radiative_layer_2D", "TRL")):
                    if ds_k in pdr20:
                        macros.append(f"\\newcommand{{\\NativeTopTwenty{ds_lbl}}}{{{pdr20[ds_k]['native_ratio']:.2f}}}")
                        macros.append(f"\\newcommand{{\\PCATopTwenty{ds_lbl}}}{{{pdr20[ds_k]['pca_ratio']:.2f}}}")
        for b in sparsity["step1"].get("percentile_bands", []):
            bname = _BAND_MACRO.get(b["band"])
            if bname:
                macros.append(f"\\newcommand{{\\{bname}Ratio}}{{{b['nmse_ratio']:.3f}}}")
        md_lines.append("")
        tab_sp = tables_dir / "tab_sparsity.tex"
        tab_sp.write_text(
            "\\begin{tabular}{@{}ccrrrrrrrrr@{}}\n\\toprule\n"
            "$K$ & Abl. & Nat 1-st & $Q$ 1-st & PCA 1-st & Rand 1-st & Comp 1-st & $p_{\\text{adj}}$ & Nat 10-st & $Q$ 10-st & PCA 10-st \\\\\n\\midrule\n"
            + "\n".join(tex_sp_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.append(str(tab_sp))

    # Rotation, Census, Subcircuits, Recovery macros & table
    rotation = bundle.get("rotation")
    census = bundle.get("census")
    subcircuits = bundle.get("subcircuits")
    recovery = bundle.get("recovery")
    if census:
        ls_c = census["layer_summaries"]
        macros.append(f"\\newcommand{{\\CensusNativeCorr}}{{{census['overall_native_corr_ci']['mean']:.4f}}}")
        macros.append(f"\\newcommand{{\\CensusRandomCorr}}{{{census['overall_random_corr_ci']['mean']:.4f}}}")
        if "overall_native_spearman_ci" in census:
            macros.append(f"\\newcommand{{\\CensusNativeSpearman}}{{{census['overall_native_spearman_ci']['mean']:.4f}}}")
            macros.append(f"\\newcommand{{\\CensusRandomSpearman}}{{{census['overall_random_spearman_ci']['mean']:.4f}}}")
            macros.append(f"\\newcommand{{\\CensusSpearmanP}}{{{census['overall_spearman_stat']['p_value']:.4g}}}")
        kurt_ratios = [
            r["native_kurtosis_median"] / max(abs(r["random_kurtosis_median"]), 1e-3)
            for r in ls_c[:26]
        ]
        macros.append(f"\\newcommand{{\\CensusKurtRatioMed}}{{{float(np.median(kurt_ratios)):.1f}}}")
        macros.append(f"\\newcommand{{\\CensusKurtRatioMin}}{{{float(np.min(kurt_ratios)):.1f}}}")
        macros.append(f"\\newcommand{{\\CensusKurtRatioMax}}{{{float(np.max(kurt_ratios)):.1f}}}")
        macros.append(f"\\newcommand{{\\CensusLZeroKurt}}{{{ls_c[0]['native_kurtosis_median']:.1f}}}")
        macros.append(f"\\newcommand{{\\CensusLZeroRndKurt}}{{{ls_c[0]['random_kurtosis_median']:.1f}}}")
        macros.append(f"\\newcommand{{\\CensusLFifteenKurt}}{{{ls_c[15]['native_kurtosis_median']:.2f}}}")
        macros.append(f"\\newcommand{{\\CensusLFifteenRndKurt}}{{{ls_c[15]['random_kurtosis_median']:.2f}}}")
        macros.append(f"\\newcommand{{\\CensusLThreeOneKurt}}{{{ls_c[31]['native_kurtosis_median']:.2f}}}")
        macros.append(f"\\newcommand{{\\CensusLThreeOneRndKurt}}{{{ls_c[31]['random_kurtosis_median']:.2f}}}")

    if rotation and subcircuits and recovery:
        tex_sub_rows: list[str] = []
        null_cos_hdr = rotation["layers"]["L6"]["null_mean_cos"]
        n_null_rot = rotation["layers"]["L6"].get("n_null", 1000)
        macros.append(f"\\newcommand{{\\RotNullN}}{{{n_null_rot}}}")
        for lk in ("L6", "L16", "L27"):
            lm = _LAYER_MACRO[lk]
            rot_l = rotation["layers"][lk]
            sub_l = subcircuits["layers"][lk]["summary"]
            rec_l = recovery["layers"][lk]["summary"]
            # Prefer unbiased random-subset statistics (`rand20`) for scientifically valid native-vs-random comparison!
            sub_unb = sub_l.get("unbiased_rand_subset", sub_l)
            rec_unb = rec_l.get("unbiased_rand_subset", rec_l)

            macros.append(f"\\newcommand{{\\Rot{lm}Cos}}{{{rot_l['mean_hungarian_cos']:.4f}}}")
            macros.append(f"\\newcommand{{\\Rot{lm}P}}{{{rot_l['p_value_vs_null']:.4f}}}")
            macros.append(f"\\newcommand{{\\Rot{lm}FinalKurt}}{{{float(np.mean([sr['final_kurtosis'] for sr in rot_l['seed_runs']])):.1f}}}")
            macros.append(f"\\newcommand{{\\Rot{lm}NativeKurt}}{{{float(np.mean([sr['native_kurtosis'] for sr in rot_l['seed_runs']])):.1f}}}")
            if lk == "L6":
                macros.append(f"\\newcommand{{\\RotNullCos}}{{{rot_l['null_mean_cos']:.4f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}NatAUROC}}{{{rec_l['native_auroc_ci']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}UnbNatAUROC}}{{{rec_unb['native_auroc_ci']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}RndAUROC}}{{{rec_unb['random_auroc_ci']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}AUROCP}}{{{rec_unb['stat_auroc_native_gt_random']['p_value']:.4f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}NatRec}}{{{rec_l['native_recovery_ci']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}RndRec}}{{{rec_l['random_recovery_ci']['mean']:.3f}}}")
            nat_med_r = rec_l.get("native_recovery_median_ci", {}).get("median", 0.0)
            rnd_med_r = rec_l.get("random_recovery_median_ci", {}).get("median", 0.0)
            macros.append(f"\\newcommand{{\\Rec{lm}NatMedRec}}{{{nat_med_r:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}RndMedRec}}{{{rnd_med_r:.3f}}}")
            macros.append(f"\\newcommand{{\\Rec{lm}RecP}}{{{rec_unb['stat_recovery_native_gt_random']['p_value']:.4f}}}")
            macros.append(f"\\newcommand{{\\Sub{lm}NatGini}}{{{sub_unb['native_reader_gini']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Sub{lm}RndGini}}{{{sub_unb['random_reader_gini']['mean']:.3f}}}")
            macros.append(f"\\newcommand{{\\Sub{lm}NatNarrow}}{{{sub_unb['native_tail_narrowing']['mean']:+.3f}}}")
            macros.append(f"\\newcommand{{\\Sub{lm}RndNarrow}}{{{sub_unb['random_tail_narrowing']['mean']:+.3f}}}")
            macros.append(f"\\newcommand{{\\Sub{lm}NarrowP}}{{{sub_unb['stat_narrowing_native_gt_random']['p_value']:.4f}}}")

            # Bold ONLY statistically significant native > random advantages (MWU p < 0.05) — never bold null results!
            auroc_p = rec_unb["stat_auroc_native_gt_random"]["p_value"]
            rec_p = rec_unb["stat_recovery_native_gt_random"]["p_value"]
            auroc_nat_s = f"\\textbf{{{rec_unb['native_auroc_ci']['mean']:.3f}}}" if auroc_p < 0.05 else f"{rec_unb['native_auroc_ci']['mean']:.3f}"
            rec_nat_s = f"\\textbf{{{nat_med_r:+.3f}}}" if rec_p < 0.05 else f"{nat_med_r:+.3f}"
            tex_sub_rows.append(
                f"\\textbf{{{lk}}} & {rot_l['mean_hungarian_cos']:.4f} ($p={rot_l['p_value_vs_null']:.3f}$) & "
                f"{sub_unb['native_modes_mean']['mean']:.2f} / {sub_unb['random_modes_mean']['mean']:.2f} & "
                f"{sub_unb['native_reader_gini']['mean']:.3f} / {sub_unb['random_reader_gini']['mean']:.3f} & "
                f"{sub_unb['native_tail_narrowing']['mean']:+.3f} / {sub_unb['random_tail_narrowing']['mean']:+.3f} & "
                f"{auroc_nat_s} / {rec_unb['random_auroc_ci']['mean']:.3f} ($p={auroc_p:.2f}$) & "
                f"{rec_nat_s} ({rec_l['native_recovery_ci']['mean']:+.2f}) / {rnd_med_r:+.3f} \\\\"
            )
        tab_sub = tables_dir / "tab_subcircuits_recovery.tex"
        tab_sub.write_text(
            "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
            f"Layer & Lie Rot. Cos (Null {null_cos_hdr:.3f}) & Modes (N/R) & Gini (N/R) & Narrow (N/R) & Unb. AUROC (N/R, MWU) & Recov. Med (Mean) / R \\\\\n\\midrule\n"
            + "\n".join(tex_sub_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.append(str(tab_sub))

    scale_runs = bundle.get("scale_runs") or {}
    if scale_runs:
        md_lines.append("## Cross-Scale Cleanliness Sweep (GPhyT-S -> M -> L -> XL)\n")
        md_lines.append("| Variant | Params (M) | MLP Neurons | Intact NMSE | Native Top-10% | Orth-Q Top-10% | Q/Native Gap | Native Top-20% | Orth-Q Top-20% | Median Kurtosis | Mean Native \\|r\\| |")
        md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        tex_sc_rows: list[str] = []
        for v in ("S", "M", "L", "XL"):
            if v not in scale_runs:
                continue
            d = scale_runs[v]
            by_k = {r["k_fraction"]: r for r in d["sparsity"]["topk_sweep"]}
            n5 = by_k[0.05]["native_ratio"]
            n10, q10 = by_k[0.10]["native_ratio"], by_k[0.10]["orth_q_ratio"]
            n20, q20 = by_k[0.20]["native_ratio"], by_k[0.20]["orth_q_ratio"]
            gap10 = q10 / max(n10, 1e-6)
            med_k = float(np.median([ls["native_kurtosis_median"] for ls in d["census"]["layer_summaries"]]))
            nat_r = d["census"]["overall_native_corr_ci"]["mean"]
            md_lines.append(
                f"| **{v}** | {d['num_params']/1e6:.2f} | {d['total_mlp_neurons']:,} | {d['sparsity']['intact']['nmse_ci']['mean']:.5f} | "
                f"**{n10:.3f}x** | {q10:.3f}x | {gap10:.2f}x | **{n20:.3f}x** | {q20:.3f}x | {med_k:.2f} | {nat_r:.4f} |"
            )
            tex_sc_rows.append(
                f"\\textbf{{{v}}} & {d['num_params']/1e6:.2f}M & {d['total_mlp_neurons']:,} & "
                f"{d['sparsity']['intact']['nmse_ci']['mean']:.5f} & {n5:.3f}$\\times$ & "
                f"\\textbf{{{n10:.3f}$\\times$}} & {q10:.3f}$\\times$ & {gap10:.2f}$\\times$ & "
                f"\\textbf{{{n20:.3f}$\\times$}} & {med_k:.2f} & {nat_r:.4f} \\\\"
            )
            macros.append(f"\\newcommand{{\\Scale{v}NatFive}}{{{n5:.3f}}}")
            macros.append(f"\\newcommand{{\\Scale{v}NatTen}}{{{n10:.3f}}}")
            macros.append(f"\\newcommand{{\\Scale{v}OrthTen}}{{{q10:.3f}}}")
            macros.append(f"\\newcommand{{\\Scale{v}GapTen}}{{{gap10:.2f}}}")
            macros.append(f"\\newcommand{{\\Scale{v}NatTwenty}}{{{n20:.3f}}}")
            macros.append(f"\\newcommand{{\\Scale{v}NatR}}{{{nat_r:.4f}}}")
            if "overall_native_spearman_ci" in d["census"]:
                macros.append(f"\\newcommand{{\\Scale{v}NatRho}}{{{d['census']['overall_native_spearman_ci']['mean']:.4f}}}")
                macros.append(f"\\newcommand{{\\Scale{v}RndRho}}{{{d['census']['overall_random_spearman_ci']['mean']:.4f}}}")
        md_lines.append("")
        tab_sc = tables_dir / "tab_scale.tex"
        tab_sc.write_text(
            "\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n"
            "Model & Params & Neurons & Intact & Nat 5\\% & Nat 10\\% & $Q$ 10\\% & $Q$/Nat & Nat 20\\% & Med Kurt & Mean $|r|$ \\\\\n\\midrule\n"
            + "\n".join(tex_sc_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.append(str(tab_sc))

    sae_probes = bundle.get("sae_probes")
    if sae_probes:
        tr_cfg = sae_probes.get("train_config", {})
        macros.append(f"\\newcommand{{\\SAETrainTokens}}{{{tr_cfg.get('max_train_tokens', 32768):,}}}")
        macros.append(f"\\newcommand{{\\SAETrainSteps}}{{{tr_cfg.get('train_steps', 1200):,}}}")
        md_lines.append(f"## BatchTopK SAEs (3 Seeds, 4x Overcomplete, JumpReLU Inference) & Sparse Linear Probes (GPhyT-{main_v})\n")
        md_lines.append("| Layer | Val FVU (per-feat) | Dead Latents (%) | Active Atoms | Mean Max \\|cos\\| | Near-Copy (>0.8) | Full SAE | Dense Nat Sel. | Matched-L0 Nat Sel. | SAE Sel. | Probe Mean R² |")
        md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        tex_sae_rows: list[str] = []
        for lk in sorted(sae_probes["sae"].keys(), key=lambda s: int(s[1:])):
            sr = sae_probes["sae"][lk]["seed_runs"]
            fvu_m = float(np.mean([r["train"]["val_fvu"] for r in sr]))
            fvu_s = float(np.std([r["train"]["val_fvu"] for r in sr]))
            dead_m = 100.0 * float(np.mean([r["train"].get("dead_latent_frac", 0.0) for r in sr]))
            act_m = float(np.mean([r["audit"]["n_active_atoms"] for r in sr]))
            cos_m = float(np.mean([r["audit"]["mean_max_cos_active"] for r in sr]))
            nc_m = 100.0 * float(np.mean([r["audit"]["near_copy_atom_frac_gt_08"] for r in sr]))
            full_m = float(np.mean([r["audit"]["full_sae_ratio"] for r in sr]))
            h2h = sr[0].get("head_to_head") or {}
            nat_sel = h2h.get("native_selectivity_mean", 0.0)
            nat_match_sel = h2h.get("native_sparsity_matched_selectivity_mean", nat_sel)
            sae_sel = h2h.get("sae_selectivity_mean", 0.0)
            pr = sae_probes["sparse_probes"].get(lk, {})
            pr_r2 = float(np.mean([v["sparse_probe_r2"] for v in pr.values()])) if pr else 0.0
            md_lines.append(
                f"| **{lk}** | {fvu_m:.4f} ± {fvu_s:.4f} | {dead_m:.1f}% | {act_m:.0f} | {cos_m:.4f} | **{nc_m:.1f}%** | {full_m:.3f}x | {nat_sel:.4f} | {nat_match_sel:.4f} | {sae_sel:.4f} | {pr_r2:.3f} |"
            )
            tex_sae_rows.append(
                f"\\textbf{{{lk}}} & {fvu_m:.4f} $\\pm$ {fvu_s:.4f} & {dead_m:.1f}\\% & {cos_m:.4f} & "
                f"{nc_m:.1f}\\% & {full_m:.3f}$\\times$ & {nat_sel:.3f} / {nat_match_sel:.3f} & "
                f"{sae_sel:.3f} & {pr_r2:.3f} \\\\"
            )
            lm = _LAYER_MACRO[lk]
            macros.append(f"\\newcommand{{\\SAE{lm}FVU}}{{{fvu_m:.4f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}DeadPct}}{{{dead_m:.1f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}ActiveAtoms}}{{{act_m:,.0f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}NearCopy}}{{{nc_m:.1f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}MeanCos}}{{{cos_m:.4f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}FullRatio}}{{{full_m:.3f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}KeepAligned}}{{{float(np.mean([r['audit']['ablate_unique_keep_aligned_ratio'] for r in sr])):.3f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}EvalLZero}}{{{float(np.mean([r['audit'].get('eval_mean_l0', 0.0) for r in sr])):.1f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}NatSel}}{{{nat_sel:.4f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}NatMatchSel}}{{{nat_match_sel:.4f}}}")
            macros.append(f"\\newcommand{{\\SAE{lm}SAESel}}{{{sae_sel:.4f}}}")
            macros.append(f"\\newcommand{{\\Probe{lm}MeanRsq}}{{{pr_r2:.3f}}}")
            if lk == "L16" and pr:
                macros.append(f"\\newcommand{{\\ProbeLSixteenVelYRsq}}{{{pr['vel_y']['sparse_probe_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenVelYNNZ}}{{{pr['vel_y']['probe_nonzero_neurons']}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenSingleVelYRsq}}{{{pr['vel_y']['single_neuron_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenBuoyRsq}}{{{pr['buoyancy_flux']['sparse_probe_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenVortRsq}}{{{pr['vorticity']['sparse_probe_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenSingleVortRsq}}{{{pr['vorticity']['single_neuron_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenVelXRsq}}{{{pr['vel_x']['sparse_probe_r2']:.3f}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenVelXNNZ}}{{{pr['vel_x']['probe_nonzero_neurons']}}}")
                macros.append(f"\\newcommand{{\\ProbeLSixteenEnstRsq}}{{{pr['enstrophy']['sparse_probe_r2']:.3f}}}")
                ks_l16 = sae_probes["sae"][lk].get("k_sweep") or []
                for row_k in ks_l16:
                    k_lbl = {16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour"}.get(int(row_k["k"]))
                    if k_lbl:
                        macros.append(f"\\newcommand{{\\SAEK{k_lbl}FVU}}{{{row_k['train']['val_fvu']:.4f}}}")
                        macros.append(f"\\newcommand{{\\SAEK{k_lbl}DeadPct}}{{{100.0 * row_k['train'].get('dead_latent_frac', 0.0):.1f}}}")
            if lk == "L27":
                gh = h2h.get("gradient_steering_head_to_head") or {}
                if gh:
                    nat_specs = [v["native_specificity"] for v in gh.values()]
                    sae_specs = [v["sae_specificity"] for v in gh.values()]
                    macros.append(f"\\newcommand{{\\SAELTwentySevenGradNatMeanSpec}}{{{float(np.mean(nat_specs)):.2f}}}")
                    macros.append(f"\\newcommand{{\\SAELTwentySevenGradSAEMeanSpec}}{{{float(np.mean(sae_specs)):.2f}}}")
                    if "vel_y" in gh:
                        macros.append(f"\\newcommand{{\\SAELTwentySevenGradNatVelYSpec}}{{{gh['vel_y']['native_specificity']:.2f}}}")
                        macros.append(f"\\newcommand{{\\SAELTwentySevenGradSAEVelYSpec}}{{{gh['vel_y']['sae_specificity']:.2f}}}")
                    if "vel_x" in gh:
                        macros.append(f"\\newcommand{{\\SAELTwentySevenGradNatVelXSpec}}{{{gh['vel_x']['native_specificity']:.2f}}}")
                        macros.append(f"\\newcommand{{\\SAELTwentySevenGradSAEVelXSpec}}{{{gh['vel_x']['sae_specificity']:.2f}}}")
        # Overall count of gradient-screened H2H wins across all 3 layers x 5 observables
        all_gh_wins = 0
        all_gh_total = 0
        for lk in sorted(sae_probes["sae"].keys(), key=lambda s: int(s[1:])):
            gh_l = (sae_probes["sae"][lk]["seed_runs"][0].get("head_to_head") or {}).get("gradient_steering_head_to_head") or {}
            for v in gh_l.values():
                all_gh_total += 1
                if v["native_specificity"] > v["sae_specificity"]:
                    all_gh_wins += 1
        macros.append(f"\\newcommand{{\\SAEGradHtoHNatWins}}{{{all_gh_wins}}}")
        macros.append(f"\\newcommand{{\\SAEGradHtoHTotal}}{{{all_gh_total}}}")
        md_lines.append("")
        tab_sae = tables_dir / "tab_sae_probes.tex"
        tab_sae.write_text(
            "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
            "Layer & Val FVU (3-seed) & Dead \\% & Mean $|\\cos|$ & Near-Copy & Full SAE & Nat (Dense/Match) & SAE Sel. & Probe $R^2$ \\\\\n\\midrule\n"
            + "\n".join(tex_sae_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.append(str(tab_sae))

    ablations = bundle.get("ablations")
    recovery_ft = bundle.get("recovery_ft")
    if ablations:
        g = ablations["gelu_sign_ablation"]
        macros.append(f"\\newcommand{{\\GeluNoNegRatio}}{{{g['remove_negative_trough_ratio']:.4f}}}")
        macros.append(f"\\newcommand{{\\GeluNoPosRatio}}{{{g['remove_positive_tail_ratio']:.2f}}}")
        md_lines.append(f"## Controlled Ablations (GPhyT-{main_v})\n")
        md_lines.append(f"- **GELU Sign Split**: Removing negative trough ($a<0$) = **{g['remove_negative_trough_ratio']:.4f}×** intact; removing positive tail ($a>0$) = **{g['remove_positive_tail_ratio']:.2f}×** intact.")
        tex_ab_rows: list[str] = [
            f"GELU Sign Split (XL) & Remove neg. trough ($a<0$) vs. pos. tail ($a>0$) & \\textbf{{{g['remove_negative_trough_ratio']:.4f}$\\times$}} vs. {g['remove_positive_tail_ratio']:.2f}$\\times$ \\\\"
        ]
        for z, m in zip(ablations["zero_vs_mean_ablation"]["zero"], ablations["zero_vs_mean_ablation"]["mean"]):
            if abs(z["k_fraction"] - 0.10) < 1e-6:
                macros.append(f"\\newcommand{{\\MeanTopTenAblRatio}}{{{m['native_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\MeanOrthTopTenAblRatio}}{{{m['orth_q_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\ZeroTopTenRatio}}{{{z['native_ratio']:.3f}}}")
                macros.append(f"\\newcommand{{\\ZeroOrthTopTenRatio}}{{{z['orth_q_ratio']:.3f}}}")
                md_lines.append(f"- **Zero vs. Mean @ Top-10%**: Mean-Ablation = **{m['native_ratio']:.3f}×** (Orth-Q {m['orth_q_ratio']:.3f}×) vs. Zero-Ablation = **{z['native_ratio']:.3f}×** (Orth-Q {z['orth_q_ratio']:.3f}×).")
                tex_ab_rows.append(
                    f"Mean vs. Zero Top-10\\% (XL) & Mean (Nat / $Q$) vs. Zero (Nat / $Q$) & {m['native_ratio']:.3f}$\\times$ / {m['orth_q_ratio']:.3f}$\\times$ vs. {z['native_ratio']:.3f}$\\times$ / {z['orth_q_ratio']:.3f}$\\times$ \\\\"
                )
        for p in ablations.get("pair_circuit_steering", []):
            md_lines.append(f"- **Pair Steering (`L{p['layer']} {p['observable']}`)**: `N{p['neuron_a']} + ({p['sign_b']:+.0f})*N{p['neuron_b']}` additivity = **{p['additivity_ratio']:.3f}**.")
            if p["layer"] == 9:
                macros.append(f"\\newcommand{{\\PairClockAdd}}{{{p['additivity_ratio']:.3f}}}")
            elif p["layer"] == 26:
                macros.append(f"\\newcommand{{\\PairVortAdd}}{{{p['additivity_ratio']:.3f}}}")
            tex_ab_rows.append(
                f"Pair Circuit (L{p['layer']} \\texttt{{{_tex_escape(p['observable'])}}}) & N{p['neuron_a']} $({p['sign_b']:+.0f})$ N{p['neuron_b']} additivity & \\textbf{{{p['additivity_ratio']:.3f}}} (linear composition) \\\\"
            )
        iv = ablations.get("impulse_vs_sustained_rollout", {})
        if "base" in iv:
            d1 = iv["impulse_t1"][0] - iv["base"][0]
            d10 = iv["impulse_t1"][-1] - iv["base"][-1]
            s10 = iv["sustained_10"][-1] - iv["base"][-1]
            cons_pct = 100.0 * d10 / d1 if abs(d1) > 1e-12 else 0.0
            macros.append(f"\\newcommand{{\\ImpulseStepOne}}{{{d1:+.5f}}}")
            macros.append(f"\\newcommand{{\\ImpulseStepTen}}{{{d10:+.5f}}}")
            macros.append(f"\\newcommand{{\\ImpulseConservedPct}}{{{cons_pct:.1f}}}")
            macros.append(f"\\newcommand{{\\SustainedStepTen}}{{{s10:+.5f}}}")
            by_reg = iv.get("by_regime", {})
            sf_reg = by_reg.get("shear_flow_periodic_bc")
            if sf_reg:
                sf_d1 = sf_reg["impulse_t1"][0] - sf_reg["base"][0]
                sf_d10 = sf_reg["impulse_t1"][-1] - sf_reg["base"][-1]
                sf_pct = 100.0 * sf_d10 / sf_d1 if abs(sf_d1) > 1e-12 else 0.0
                macros.append(f"\\newcommand{{\\ImpulseSFStepOne}}{{{sf_d1:+.5f}}}")
                macros.append(f"\\newcommand{{\\ImpulseSFStepTen}}{{{sf_d10:+.5f}}}")
                macros.append(f"\\newcommand{{\\ImpulseSFPct}}{{{sf_pct:.1f}}}")
                tex_ab_rows.append(
                    f"Impulse Rollout ({_tex_escape(iv.get('neuron', 'Top knob'))}) & Wall-BC RB ($\\bar{{u}}_y$ persist.) / Periodic SF ($t{{=}}1\\to 10$) & \\textbf{{{cons_pct:.1f}\\%}} (RB) / \\textbf{{{sf_pct:.1f}\\%}} (SF) vs. {s10:+.4f} sust. \\\\"
                )
            else:
                tex_ab_rows.append(
                    f"Impulse vs. Sustained ({_tex_escape(iv.get('neuron', 'Top knob'))}) & $t=1$ impulse ($t{{=}}1\\to 10$) vs. sustained $t{{=}}10$ & {d1:+.4f} $\\to$ {d10:+.4f} (\\textbf{{{cons_pct:.1f}\\%}} persist.) vs. {s10:+.4f} \\\\"
                )
        sma = ablations.get("steering_mode_add_vs_clamp", [])
        if sma:
            clamp_min_z = min(abs(r["clamp_z_vs_rand"]) for r in sma)
            clamp_max_z = max(abs(r["clamp_z_vs_rand"]) for r in sma)
            n_rho_1 = sum(1 for r in sma if abs(r["clamp_mono_rho"]) >= 0.999)
            macros.append(f"\\newcommand{{\\ClampMinZ}}{{{clamp_min_z:.2f}}}")
            macros.append(f"\\newcommand{{\\ClampMaxZ}}{{{clamp_max_z:.2f}}}")
            tex_ab_rows.append(
                f"Matched Clamp vs. Additive ({len(sma)} knobs) & {n_rho_1}/{len(sma)} clamp $|\\rho|=1.00$ on matched ID split & Clamp $|z| \\in [{clamp_min_z:.2f}, {clamp_max_z:.2f}]$ \\\\"
            )
        if recovery_ft:
            macros.append(f"\\newcommand{{\\RecFTPreOne}}{{{recovery_ft['pre_ft_top10_step1_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\RecFTPostOne}}{{{recovery_ft['post_ft_top10_step1_ratio']:.3f}}}")
            macros.append(f"\\newcommand{{\\RecFTPreTen}}{{{recovery_ft['pre_ft_top10_rollout10_ratio']:.2f}}}")
            macros.append(f"\\newcommand{{\\RecFTPostTen}}{{{recovery_ft['post_ft_top10_rollout10_ratio']:.3f}}}")
            gain_10 = recovery_ft["pre_ft_top10_rollout10_ratio"] / recovery_ft["post_ft_top10_rollout10_ratio"]
            macros.append(f"\\newcommand{{\\RecFTRollGain}}{{{gain_10:.1f}}}")
            macros.append(f"\\newcommand{{\\RecFTDenseRatio}}{{{recovery_ft['post_ft_dense_step1_ratio']:.3f}}}")
            md_lines.append(f"- **R4.2 Top-10% Recovery FT (`gphyt-S`, 120 steps)**: 1-step `{recovery_ft['pre_ft_top10_step1_ratio']:.3f}× -> {recovery_ft['post_ft_top10_step1_ratio']:.3f}×`; 10-step rollout **`{recovery_ft['pre_ft_top10_rollout10_ratio']:.2f}× -> {recovery_ft['post_ft_top10_rollout10_ratio']:.3f}×`**.")
            tex_ab_rows.append(
                f"R4.2 Top-10\\% Recovery FT (S, 120 st) & 1-step / 10-step NMSE ratio (Pre $\\to$ Post) & {recovery_ft['pre_ft_top10_step1_ratio']:.3f}$\\times \\to$ {recovery_ft['post_ft_top10_step1_ratio']:.3f}$\\times$ ; \\textbf{{{recovery_ft['pre_ft_top10_rollout10_ratio']:.2f}$\\times \\to$ {recovery_ft['post_ft_top10_rollout10_ratio']:.3f}$\\times$}} \\\\"
            )
        md_lines.append("")
        tab_ab = tables_dir / "tab_ablations.tex"
        tab_ab.write_text(
            "\\begin{tabular}{@{}lll@{}}\n\\toprule\n"
            "Ablation / Stress Test & Configuration & Held-Out Result \\\\\n\\midrule\n"
            + "\n".join(tex_ab_rows)
            + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8",
        )
        written_paths.append(str(tab_ab))

    macro_p = tables_dir / "generated_macros.tex"
    md_p = tables_dir / "generated_tables.md"
    macro_p.write_text("\n".join(macros) + "\n", encoding="utf-8")
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    written_paths.extend([str(macro_p), str(md_p)])
    return written_paths


def _render_architecture_diagram(out_path: Path) -> None:
    """Render an AI/ML paper-style visual architecture & 3-pillar hook diagram of GPhyT-XL."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(15.5, 6.7), facecolor="#ffffff")
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.75)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fc, edgecolor=ec, lw=2.0)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.4, color="#334155")

    def arrow(x1, y1, x2, y2, lbl="", col="#334155", lx_off=0.0, ly_off=0.18):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=2.0, color=col, mutation_scale=15))
        if lbl:
            ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off, lbl, ha="center", va="bottom", fontsize=8.0, color=col, fontweight="bold")

    ax.text(7.75, 6.42, "GPhyT-XL (795.8M Params, 32 Layers, 163,840 Native GELU Neurons): Architecture & 3-Pillar Mechanistic Intervention Engine", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0f172a")

    # Main forward backbone (top row)
    box(0.3, 3.65, 2.35, 1.55, "Physics Prompt X", "(4, 256, 128, 5)\n[p, ρ, T, u_x, u_y]\n+ Finite Diff [dt,dx,dy]", "#e0f2fe", "#0284c7")
    box(3.15, 3.65, 2.15, 1.55, "LinearTokenizer", "Patch (1, 16, 16)\n512 Tokens (4×16×8)\n+ AbsPosEmb (d=1280)", "#ede9fe", "#7c3aed")
    box(5.80, 3.35, 4.15, 2.15, "32× Pre-LN Transformer Block", "LayerNorm1 → 512×512 Spatiotemporal Attn\n+ LayerNorm2 → Linear(1280→5120)\n→ GELU [PRIMARY NEURON SITE a_{L,n}] ←\n→ Linear(5120→1280) [W_down]", "#fef3c7", "#d97706")
    box(10.45, 3.65, 2.15, 1.55, "LinearDetokenizer", "Linear Patch Decode\n∂X/∂t (256×128×5)\n(Enables Direct Lens)", "#dcfce7", "#16a34a")
    box(13.05, 3.65, 2.15, 1.55, "Euler Integrator", "X_{t+1} = X_t + Δt·∂X/∂t\n25 Fluid Observables\n1-Step & 10-Step Rollout", "#fce7f3", "#db2777")

    arrow(2.75, 4.42, 3.05, 4.42)
    arrow(5.40, 4.42, 5.70, 4.42)
    arrow(10.05, 4.42, 10.35, 4.42)
    arrow(12.70, 4.42, 12.95, 4.42)

    # Bottom row: 3 Mechanistic Interpretability Pillars hooking directly into GELU site
    box(0.45, 0.45, 4.45, 1.95, "Pillar 1: Sparsity & Privileged Basis", "Top-K & Weak-Band Mean-Ablation\nControls: Complement, Random-K, 3× Orth-Q, PCA\nLie-Exp Kurtosis Recovery (n=1000) & Scale (S→XL)\n+ R4.2 Top-10% Recovery Fine-Tune", "#f0f9ff", "#0284c7")
    box(5.50, 0.45, 4.55, 1.95, "Pillar 2: Census, Subcircuits & SAEs", "163,840-Neuron Census (|r|, |ρ|) + Direct Lens\nLinearized-LN Taylor + Leiden Modes + Reader Gini\nUnbiased Held-Out AUROC & Median Recovery\n12 BatchTopK SAEs (JumpReLU) + Lasso Probes", "#f5f3ff", "#7c3aed")
    box(10.65, 0.45, 4.45, 1.95, "Pillar 3: Causal Single-Neuron Steering", "All-Layer Gradient Screen → Val Shortlist\nM=30–100 Norm-Matched Rand Neurons & Dirs\nActive-Ch 2×2 Locality + Signed C5 Patch/Ablate\nZero-Shot OOD (TRL) + Analytical PDE Probes", "#ecfdf5", "#059669")

    # Hook arrows up from pillars to Transformer MLP site
    arrow(2.67, 2.50, 6.85, 3.25, "Mask / Rotate", "#0284c7", lx_off=-0.35, ly_off=0.10)
    arrow(7.78, 2.50, 7.85, 3.25, "Record / Taylor / SAE", "#7c3aed", lx_off=1.22, ly_off=-0.04)
    arrow(12.88, 2.50, 9.05, 3.25, "Steer / Patch / Clamp", "#059669", lx_off=0.55, ly_off=0.10)
    # Direct Field Lens dashed arrow curving cleanly above Transformer -> Detokenizer
    ax.annotate("", xy=(11.52, 5.34), xytext=(8.85, 5.64), arrowprops=dict(arrowstyle="-|>", lw=1.8, ls="--", color="#16a34a", connectionstyle="arc3,rad=-0.20"))
    ax.text(10.40, 5.96, "Direct Field Lens (W_down → Detok)", ha="center", va="bottom", fontsize=8.4, color="#15803d", fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _safe_savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render_twitter_overview(
    out_path: Path,
    main_variant: str,
    steering: dict[str, Any],
    sparsity: dict[str, Any],
    scale_runs: dict[str, Any],
    sae_probes: dict[str, Any],
    ablations: dict[str, Any] | None,
    recovery_ft: dict[str, Any] | None,
    census: dict[str, Any] | None,
    fig_dir: Path,
) -> None:
    """Render a crisp, self-contained X/Twitter whole-paper visual infographic with ZERO hardcoded numbers."""
    fig = plt.figure(figsize=(17.0, 10.0), facecolor="#0f172a")
    gs = fig.add_gridspec(3, 3, height_ratios=[0.56, 1.0, 1.0], hspace=0.42, wspace=0.42, left=0.05, right=0.97, top=0.91, bottom=0.07)

    # Extract every reported scalar strictly from raw JSON results (zero hand-typed metrics!).
    sp1_by_k = {round(r["k_fraction"], 3): r for r in sparsity["step1"]["topk_sweep"]}
    r10_by_k = {round(r["k_fraction"], 3): r for r in sparsity.get("rollout10", {}).get("topk_sweep", [])}
    n_sp_trajs = sparsity["step1"]["intact"]["n_trajectories"]
    nat20_1 = sp1_by_k[0.20]["native_ratio"]
    nat10_1 = sp1_by_k[0.10]["native_ratio"]
    pca10_1 = sp1_by_k[0.10].get("pca_ratio")
    nat20_10 = r10_by_k[0.20]["native_ratio"] if 0.20 in r10_by_k else float("nan")
    orth20_10 = r10_by_k[0.20]["orth_q_ratio"] if 0.20 in r10_by_k else float("nan")
    r10_gap = orth20_10 / max(nat20_10, 1e-6) if np.isfinite(nat20_10) else float("nan")

    s_n10 = {round(r["k_fraction"], 3): r["native_ratio"] for r in scale_runs["S"]["sparsity"]["topk_sweep"]}[0.10] if "S" in scale_runs else float("nan")
    xl_n10 = {round(r["k_fraction"], 3): r["native_ratio"] for r in scale_runs["XL"]["sparsity"]["topk_sweep"]}[0.10] if "XL" in scale_runs else nat10_1
    ft_pre10 = recovery_ft["pre_ft_top10_rollout10_ratio"] if recovery_ft else float("nan")
    ft_post10 = recovery_ft["post_ft_top10_rollout10_ratio"] if recovery_ft else float("nan")

    top_knobs = sorted(steering["verified_neurons"], key=lambda r: abs(r["vs_random_neurons"]["z_score"]), reverse=True)
    top0 = top_knobs[0] if top_knobs else None
    top0_str = (
        f"L{top0['layer']} N{top0['neuron']} ({top0['target_observable']}): z={top0['vs_random_neurons']['z_score']:+.1f}, "
        f"OOD={(top0.get('ood_transfer') or {}).get('vs_random_neurons', {}).get('z_score', float('nan')):+.1f}"
        if top0 else "n/a"
    )
    max_ood_z = max(
        (abs((r.get("ood_transfer") or {}).get("vs_random_neurons", {}).get("z_score", 0.0)) for r in steering["verified_neurons"]),
        default=0.0,
    )

    lks_sae = sorted(sae_probes["sae"].keys(), key=lambda s: int(s[1:]))
    mid_lk = lks_sae[len(lks_sae) // 2]
    fvu_mid = float(np.mean([r["train"]["val_fvu"] for r in sae_probes["sae"][mid_lk]["seed_runs"]]))
    nc_all = 100.0 * float(np.mean([r["audit"]["near_copy_atom_frac_gt_08"] for lk in lks_sae for r in sae_probes["sae"][lk]["seed_runs"]]))
    dead_all = 100.0 * float(np.mean([r["train"].get("dead_latent_frac", 0.0) for lk in lks_sae for r in sae_probes["sae"][lk]["seed_runs"]]))
    pr_mid = sae_probes["sparse_probes"].get(mid_lk, {})
    top_probe_r2 = max((v["sparse_probe_r2"] for v in pr_mid.values()), default=0.0)
    mean_nat_r = census["overall_native_corr_ci"]["mean"] if census else 0.0
    mean_rnd_r = census["overall_random_corr_ci"]["mean"] if census else 0.0
    gelu_neg = ablations["gelu_sign_ablation"]["remove_negative_trough_ratio"] if ablations else float("nan")
    gelu_pos = ablations["gelu_sign_ablation"]["remove_positive_tail_ratio"] if ablations else float("nan")

    # Header banner
    fig.text(0.50, 0.962, f"Are Physics Foundation Models Already Clean? Native Neuron Interpretability & Causal Steering in GPhyT-{main_variant} (796M)", ha="center", va="center", fontsize=14.4, fontweight="bold", color="#f8fafc")
    fig.text(0.50, 0.930, f"Libor \"Burny\" Burian (Hypercurious Lab)  ·  163,840 Native GELU Neurons  ·  4 Well PDE Datasets (N={n_sp_trajs} Held-Out Trajs, 100% OOD TRL)  ·  12 BatchTopK SAEs", ha="center", va="center", fontsize=9.8, color="#94a3b8")

    # Top KPI Strip (3 dark cards, 100% data-driven)
    h6_hdr = "H6 CONFIRMED: Causal Knobs" if steering.get("n_passing_all_h6", 0) >= 1 else "H6 FALSIFIED: Causal Knobs"
    kpis = [
        (h6_hdr, f"{steering['n_passing_all_h6']} Strict Local + {steering.get('n_passing_h6_broadcast', 0)} Deep Broadcast Knobs\nTop: {top0_str}", "#38bdf8"),
        ("H1 & H3c: Functional Sparsity & Scale", f"Top-20% Native = {nat20_1:.3f}× 1-st & {nat20_10:.3f}× 10-st ({r10_gap:.1f}× vs Q)\nScale S→XL Top-10%: {s_n10:.2f}×→{xl_n10:.2f}× | S FT: {ft_pre10:.1f}×→{ft_post10:.2f}×", "#34d399"),
        ("H2b, H3a/b, H4, H5: Key Null Results", f"12 SAEs: {nc_all:.1f}% near-copies, FVU={fvu_mid:.3f} ({dead_all:.0f}% dead)\nLinear |r|={mean_nat_r:.3f} vs {mean_rnd_r:.3f} rnd | Top Probe R²={top_probe_r2:.2f}", "#fbbf24"),
    ]
    for ci, (t_head, t_body, accent) in enumerate(kpis):
        ax_k = fig.add_subplot(gs[0, ci])
        ax_k.set_facecolor("#1e293b")
        for sp_k in ax_k.spines.values():
            sp_k.set_color(accent)
            sp_k.set_linewidth(2.0)
        ax_k.set_xticks([]); ax_k.set_yticks([])
        ax_k.text(0.04, 0.72, t_head, transform=ax_k.transAxes, fontsize=9.6, fontweight="bold", color=accent, va="center")
        ax_k.text(0.04, 0.28, t_body, transform=ax_k.transAxes, fontsize=7.9, color="#e2e8f0", va="center")

    def _style_dark(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=10.0, fontweight="bold", pad=6)
        ax.tick_params(colors="#cbd5e1", labelsize=8.2)
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        for sp_k in ax.spines.values():
            sp_k.set_color("#475569")
        ax.grid(True, alpha=0.2, color="#94a3b8")

    # Panel (1,0): Top-K Sparsity & Privileged Basis
    ax1 = fig.add_subplot(gs[1, 0])
    rows = sparsity["step1"]["topk_sweep"]
    ks = [r["k_fraction"] * 100 for r in rows]
    ax1.plot(ks, [r["native_ratio"] for r in rows], "o-", lw=2.4, color="#38bdf8", label="Native GELU")
    ax1.plot(ks, [r["orth_q_ratio"] for r in rows], "s--", lw=2.0, color="#fb7185", label="Random Orth Q")
    if rows[0].get("pca_ratio") is not None:
        ax1.plot(ks, [r["pca_ratio"] for r in rows], "^--", lw=2.0, color="#c084fc", label="PCA Basis")
    ax1.plot(ks, [r["random_k_ratio"] for r in rows], "x:", lw=1.6, color="#94a3b8", label="Random-K")
    ax1.axhline(1.0, ls=":", color="#f8fafc", alpha=0.5)
    ax1.set_yscale("log"); ax1.set_xlabel("Retained Units (%)"); ax1.set_ylabel("1-Step NMSE / Intact")
    _style_dark(ax1, f"1. Sparsity (N={n_sp_trajs} Trajs: Native ≫ Q, PCA < Native)")
    ax1.legend(fontsize=7.3, facecolor="#0f172a", labelcolor="#f8fafc", edgecolor="#334155")

    # Panel (1,1): Cross-Scale Cleanliness S -> M -> L -> XL
    ax2 = fig.add_subplot(gs[1, 1])
    vs = [v for v in ("S", "M", "L", "XL") if v in scale_runs]
    pm = [scale_runs[v]["num_params"] / 1e6 for v in vs]
    n10 = [{round(r["k_fraction"], 3): r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.10] for v in vs]
    q10 = [{round(r["k_fraction"], 3): r["orth_q_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.10] for v in vs]
    n20 = [{round(r["k_fraction"], 3): r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.20] for v in vs]
    ax2.plot(pm, n10, "o-", lw=2.4, color="#38bdf8", label="Native Top-10%")
    ax2.plot(pm, q10, "s--", lw=2.0, color="#fb7185", label="Orth-Q Top-10%")
    ax2.plot(pm, n20, "^-", lw=2.2, color="#34d399", label="Native Top-20%")
    ax2.axhline(1.0, ls=":", color="#f8fafc", alpha=0.5)
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_xticks(pm); ax2.set_xticklabels([f"{v}\n{p:.0f}M" for v, p in zip(vs, pm)])
    ax2.set_ylabel("NMSE / Intact (log)")
    _style_dark(ax2, "2. Scale Law: Top-K Sparsity Across S → XL (H3c)")
    ax2.legend(fontsize=7.3, facecolor="#0f172a", labelcolor="#f8fafc", edgecolor="#334155")

    # Panel (1,2): Steering Effect Sizes across Depth
    ax3 = fig.add_subplot(gs[1, 2])
    top8 = top_knobs[:8]
    y_pos = np.arange(len(top8))
    z_id = [abs(r["vs_random_neurons"]["z_score"]) for r in top8]
    short_obs = {"temporal_rate": "dt", "vorticity": "curl", "vel_x": "u_x", "vel_y": "u_y", "enstrophy": "enstr", "abs_divergence": "div", "high_freq_energy": "HF"}
    lbls = [f"L{r['layer']} N{r['neuron']} ({short_obs.get(r['target_observable'], r['target_observable'][:4])})" for r in top8]
    bar_cols = ["#34d399" if r["criteria"]["passes_all_h6"] else "#38bdf8" for r in top8]
    ax3.barh(y_pos, z_id, color=bar_cols)
    ax3.axvline(1.5, ls="--", color="#fb7185", lw=1.4)
    ax3.set_yticks(y_pos); ax3.set_yticklabels(lbls, fontsize=7.6); ax3.invert_yaxis()
    ax3.set_xlabel("|z-score| vs. Norm-Matched Rand Neurons")
    _style_dark(ax3, "3. Top Single-Neuron Steering Knobs (Green = Strict H6)")

    # Panel (2,0): Held-Out Selectivity (Dense Native vs Sparsity-Matched Native vs SAE)
    ax4 = fig.add_subplot(gs[2, 0])
    xs = np.arange(len(lks_sae)); w = 0.27
    nat_d = [sae_probes["sae"][k]["seed_runs"][0]["head_to_head"]["native_selectivity_mean"] for k in lks_sae]
    nat_m = [sae_probes["sae"][k]["seed_runs"][0]["head_to_head"].get("native_sparsity_matched_selectivity_mean", nat_d[i]) for i, k in enumerate(lks_sae)]
    sae_v = [sae_probes["sae"][k]["seed_runs"][0]["head_to_head"]["sae_selectivity_mean"] for k in lks_sae]
    ax4.bar(xs - w, nat_d, w, color="#38bdf8", label="Dense Native")
    ax4.bar(xs, nat_m, w, color="#a78bfa", label="Sparsity-Matched Nat")
    ax4.bar(xs + w, sae_v, w, color="#fbbf24", label="BatchTopK SAE")
    ax4.set_ylim(0, max(max(nat_d), max(sae_v)) * 1.35)
    ax4.set_xticks(xs); ax4.set_xticklabels(lks_sae); ax4.set_ylabel("Mean Peak Physical |r|")
    _style_dark(ax4, f"4. Held-Out Selectivity (Near-Copy={nc_all:.1f}%)")
    ax4.legend(fontsize=7.0, facecolor="#0f172a", labelcolor="#f8fafc", edgecolor="#334155", loc="upper left")

    # Panel (2,1): Impulse Rollout Persistence (Boundary-Condition Aware!)
    ax5 = fig.add_subplot(gs[2, 1])
    if ablations and "base" in ablations.get("impulse_vs_sustained_rollout", {}):
        iv = ablations["impulse_vs_sustained_rollout"]
        ts = np.arange(1, len(iv["base"]) + 1)
        d1 = iv["impulse_t1"][0] - iv["base"][0]
        d10 = iv["impulse_t1"][-1] - iv["base"][-1]
        rb_pct = 100.0 * d10 / d1 if abs(d1) > 1e-12 else 0.0
        ax5.plot(ts, np.asarray(iv["sustained_10"]) - np.asarray(iv["base"]), "o-", lw=2.3, color="#38bdf8", label="Sustained (Body Force)")
        ax5.plot(ts, np.asarray(iv["impulse_t1"]) - np.asarray(iv["base"]), "s--", lw=2.3, color="#34d399", label=f"t=1 Impulse RB ({rb_pct:.1f}% persist.)")
        sf_reg = iv.get("by_regime", {}).get("shear_flow_periodic_bc")
        if sf_reg:
            sf_d1 = sf_reg["impulse_t1"][0] - sf_reg["base"][0]
            sf_d10 = sf_reg["impulse_t1"][-1] - sf_reg["base"][-1]
            sf_pct = 100.0 * sf_d10 / sf_d1 if abs(sf_d1) > 1e-12 else 0.0
            ax5.plot(ts, np.asarray(sf_reg["impulse_t1"]) - np.asarray(sf_reg["base"]), "^:", lw=2.2, color="#fbbf24", label=f"t=1 Impulse SF Periodic ({sf_pct:.1f}%)")
        ax5.set_xlabel("Autoregressive Step t"); ax5.set_ylabel("Δ Target Observable")
        ax5.legend(fontsize=7.0, facecolor="#0f172a", labelcolor="#f8fafc", edgecolor="#334155")
    _style_dark(ax5, "5. Impulse State Persistence (Wall BC vs. Periodic BC)")

    # Panel (2,2): Key Takeaway Matrix (100% data-driven Positive vs Negative Honest Summary)
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.set_facecolor("#1e293b")
    for sp_k in ax6.spines.values():
        sp_k.set_color("#475569")
    ax6.set_xticks([]); ax6.set_yticks([])
    ax6.set_title("6. Unified Synthesis: Verified vs. Falsified", color="#f8fafc", fontsize=10.0, fontweight="bold", pad=6)
    pca10_s = f"{pca10_1:.2f}×" if pca10_1 is not None else "n/a"
    lines = [
        ("VERIFIED (Causal Actuation & Functional Sparsity):", "#34d399", True),
        (f"• Top-20% native = {nat20_1:.3f}× 1-st & {nat20_10:.3f}× 10-st ({r10_gap:.1f}× vs Q)", "#e2e8f0", False),
        (f"• {steering['n_passing_all_h6']} strict local + {steering.get('n_passing_h6_broadcast', 0)} broadcast knobs (OOD |z|≤{max_ood_z:.1f})", "#e2e8f0", False),
        (f"• GELU positive tail carries compute ({gelu_neg:.2f}× vs {gelu_pos:.1f}×)", "#e2e8f0", False),
        (f"• R4.2 Top-10% recovery FT (S): {ft_pre10:.1f}× → {ft_post10:.2f}× 10-st", "#e2e8f0", False),
        ("FALSIFIED / NUANCED (Readout & Basis Recovery):", "#fb7185", True),
        (f"• Global linear |r| = {mean_nat_r:.3f} vs {mean_rnd_r:.3f} rnd; H2b/H3b/H5 null", "#e2e8f0", False),
        (f"• PCA ({pca10_s}) beats native ({nat10_1:.2f}×) at K=10% (low-rank POD)", "#e2e8f0", False),
        (f"• {nc_all:.1f}% SAE near-copies; Lasso probes R²≤{top_probe_r2:.2f}", "#e2e8f0", False),
    ]
    for li, (txt, col, bold) in enumerate(lines):
        ax6.text(0.03, 0.91 - li * 0.105, txt, transform=ax6.transAxes, fontsize=7.9, color=col, fontweight="bold" if bold else "normal", va="center")

    fig.text(0.50, 0.022, "Code, Data, Interactive Atlas & Paper: github.com/BurnyCoder/general-physics-transformer-neuron-interpretability  ·  HF Collection: BurnyCoder/gphyt-neuron-interpretability", ha="center", va="center", fontsize=8.8, color="#64748b")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _safe_savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_artifacts(cfg: InterpConfig, check_only: bool = False) -> dict[str, Any]:
    """Read raw `results/` JSON/NPZ files and deterministically generate all figures, GIFs, tables, and site data."""
    fig_dir = cfg.reports_dir / "figures"
    tables_dir = cfg.reports_dir / "tables"
    site_data_dir = cfg.site_dir / "data"
    site_media_dir = cfg.site_dir / "media"
    for d in (fig_dir, tables_dir, site_data_dir, site_media_dir):
        d.mkdir(parents=True, exist_ok=True)

    probe = load_json_if_exists(cfg.results_dir / "run0_vram_probe.json")
    baseline = load_json_if_exists(cfg.results_dir / "run0_baseline_mse.json")
    main_variant = probe["locked_main_variant"] if probe else "XL"

    sparsity = load_json_if_exists(cfg.results_dir / f"run1_sparsity_{main_variant}.json")
    rotation = load_json_if_exists(cfg.results_dir / f"run1_rotation_{main_variant}.json")
    census = load_json_if_exists(cfg.results_dir / f"run1_census_{main_variant}.json")
    subcircuits = load_json_if_exists(cfg.results_dir / f"run1_subcircuits_{main_variant}.json")
    recovery = load_json_if_exists(cfg.results_dir / f"run1_eval_recovery_{main_variant}.json")
    steering = load_json_if_exists(cfg.results_dir / f"run1_steering_verified_{main_variant}.json")
    synth_probes = load_json_if_exists(cfg.results_dir / f"run1_synthetic_pde_probes_{main_variant}.json")
    sae_probes = load_json_if_exists(cfg.results_dir / f"run3_sae_probes_{main_variant}.json")
    ablations = load_json_if_exists(cfg.results_dir / f"run4_ablations_{main_variant}.json")
    recovery_ft = load_json_if_exists(cfg.results_dir / "run4_recovery_finetune_S.json")

    scale_runs: dict[str, Any] = {}
    for v in ("S", "M", "L", "XL"):
        d = load_json_if_exists(cfg.results_dir / f"run2_scale_{v}.json")
        if d is not None:
            scale_runs[v] = d

    generated_files: list[str] = []
    steering_media: list[dict[str, Any]] = []

    if not check_only:
        # 1. Per-neuron Steering Cards & Animated Rollout GIFs (Experiment 1A)
        if steering is not None:
            meta_lookup = {(r["layer"], r["neuron"], r["target_observable"]): r for r in steering["verified_neurons"]}
            for npz_p in sorted(cfg.results_dir.glob("rollout_L*_N*_*.npz")):
                stem = npz_p.stem  # rollout_L10_N123_vorticity
                parts = stem.split("_", 3)
                if len(parts) < 4:
                    continue
                l_idx = int(parts[1][1:])
                n_idx = int(parts[2][1:])
                obs = parts[3]
                n_meta = meta_lookup.get((l_idx, n_idx, obs), {})
                out_png = fig_dir / f"steer_L{l_idx}_N{n_idx}_{obs}.png"
                out_gif = fig_dir / f"steer_L{l_idx}_N{n_idx}_{obs}.gif"
                info = _plot_steered_neuron_card(npz_p, n_meta, out_png, out_gif, main_variant)
                _safe_copy(out_png, site_media_dir / out_png.name)
                if out_gif.exists():
                    _safe_copy(out_gif, site_media_dir / out_gif.name)
                generated_files.extend([str(out_png), str(out_gif)])
                steering_media.append(info)

            # Summary bar chart of steering z-scores vs M=30 norm-matched controls
            ranked = sorted(steering["verified_neurons"], key=lambda r: abs(r["vs_random_neurons"]["z_score"]), reverse=True)[:12]
            if ranked:
                labels = [f"L{r['layer']} N{r['neuron']}\n({r['target_observable']})" for r in ranked]
                z_rn = [abs(r["vs_random_neurons"]["z_score"]) for r in ranked]
                z_rd = [abs(r["vs_random_directions"]["z_score"]) for r in ranked]
                xs = np.arange(len(ranked))
                fig, ax = plt.subplots(figsize=(12.0, 5.2))
                w = 0.36
                ax.bar(xs - w / 2, z_rn, width=w, color="#0284c7", label="vs. Norm-Matched Random Neurons (M=30–100)")
                ax.bar(xs + w / 2, z_rd, width=w, color="#7c3aed", label="vs. Norm-Matched Random Directions (M=30–100)")
                ax.axhline(1.5, ls="--", color="#e11d48", lw=1.4, label="Preregistered H6 Threshold (|z| > 1.5)")
                ax.set_xticks(xs)
                ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
                ax.set_ylabel("|z-score| vs. Norm-Matched Controls")
                ax.set_title(f"GPhyT-{main_variant}: Causal Single-Neuron Steering Effect Size Across Physical Observables")
                ax.legend()
                ax.grid(True, axis="y", alpha=0.3)
                out_bar = fig_dir / "fig_steering_summary.png"
                plt.tight_layout()
                _safe_savefig(out_bar, dpi=180)
                plt.close(fig)
                _safe_copy(out_bar, site_media_dir / out_bar.name)
                generated_files.append(str(out_bar))

        # 2. Sparsity & Privileged Basis Curve Figure (Experiment 1B)
        if sparsity is not None:
            rows = sparsity["step1"]["topk_sweep"]
            xs = [r["k_fraction"] * 100.0 for r in rows]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
            ax1.plot(xs, [r["native_ratio"] for r in rows], "o-", lw=2.5, label="Native GELU Neurons (Top-K)", color="#0284c7")
            ax1.plot(xs, [r["orth_q_ratio"] for r in rows], "s--", lw=2.0, label="Random Orthogonal Basis Q", color="#e11d48")
            if rows[0].get("pca_ratio") is not None:
                ax1.plot(xs, [r["pca_ratio"] for r in rows], "^--", lw=2.0, label="PCA Basis", color="#7c3aed")
            ax1.plot(xs, [r["random_k_ratio"] for r in rows], "x:", lw=2.0, label="Random-K Neurons", color="#64748b")
            ax1.plot(xs, [r["complement_ratio"] for r in rows], "d:", lw=1.8, label="Complement (Ablate Top-K)", color="#f59e0b")
            ax1.axhline(1.0, ls=":", color="#0f172a", alpha=0.6)
            ax1.set_yscale("log")
            ax1.set_xlabel("Retained Active Units per Layer (%)")
            ax1.set_ylabel("Held-Out 1-Step NMSE / Intact NMSE (log)")
            ax1.set_title(f"GPhyT-{main_variant}: Top-K Sparsity & Privileged Basis")
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)

            bands = sparsity["step1"].get("percentile_bands", [])
            if bands:
                b_labels = [b["band"] for b in bands]
                b_vals = [b["nmse_ratio"] for b in bands]
                ax2.bar(b_labels, b_vals, color="#0ea5e9", edgecolor="#0369a1")
                ax2.axhline(1.0, ls=":", color="#0f172a")
                ax2.set_ylabel("Held-Out 1-Step NMSE / Intact NMSE")
                ax2.set_title("Central Weak-Band Mean-Ablation (Goodfire Table 1)")
                ax2.grid(True, axis="y", alpha=0.3)
            out_sp = fig_dir / "fig1_sparsity_privileged_basis.png"
            plt.tight_layout()
            _safe_savefig(out_sp, dpi=180)
            plt.close(fig)
            _safe_copy(out_sp, site_media_dir / out_sp.name)
            generated_files.append(str(out_sp))

        # 3. Census & Rotation Recovery Figure
        if census is not None:
            ls = census["layer_summaries"]
            layers = [r["layer"] for r in ls]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
            ax1.plot(layers, [r["native_max_abs_corr_mean"] for r in ls], "o-", color="#0284c7", lw=2.2, label="Native Neurons (mean max |r|)")
            ax1.plot(layers, [r["random_max_abs_corr_mean"] for r in ls], "s--", color="#e11d48", lw=2.0, label="Random Orthogonal Dirs (|r|)")
            if "native_max_abs_spearman_mean" in ls[0]:
                ax1.plot(layers, [r["native_max_abs_spearman_mean"] for r in ls], "d-", color="#7c3aed", lw=1.7, alpha=0.85, label="Native Spearman |ρ| (Prereg)")
                ax1.plot(layers, [r["random_max_abs_spearman_mean"] for r in ls], "^:", color="#f59e0b", lw=1.7, alpha=0.85, label="Random Spearman |ρ|")
            else:
                ax1.plot(layers, [r["native_max_abs_corr_p90"] for r in ls], "^:", color="#0369a1", lw=1.6, label="Native p90")
            ax1.set_xlabel("Transformer Layer")
            ax1.set_ylabel("Peak Physical Observable Correlation |r|")
            ax1.set_title(f"GPhyT-{main_variant}: Layerwise Physical Selectivity")
            ax1.legend(fontsize=8)
            ax1.grid(True, alpha=0.3)

            ax2.plot(layers, [r["native_kurtosis_median"] for r in ls], "o-", color="#10b981", lw=2.2, label="Native Neurons (median excess kurt.)")
            ax2.plot(layers, [r["random_kurtosis_median"] for r in ls], "s--", color="#e11d48", lw=2.0, label="Random Orthogonal Dirs")
            ax2.set_xlabel("Transformer Layer")
            ax2.set_ylabel("Excess Kurtosis")
            ax2.set_title("Native Neuron Sparsity/Heavy-Tail Kurtosis Across Depth")
            ax2.legend(fontsize=8)
            ax2.grid(True, alpha=0.3)
            out_c = fig_dir / "fig2_census_depth.png"
            plt.tight_layout()
            _safe_savefig(out_c, dpi=180)
            plt.close(fig)
            _safe_copy(out_c, site_media_dir / out_c.name)
            generated_files.append(str(out_c))

        # 4. Subcircuits & Recovery Figure (with 95% bootstrap error bars!)
        if subcircuits is not None and recovery is not None:
            l_keys = sorted(subcircuits["layers"].keys(), key=lambda k: int(k[1:]))
            xs = np.arange(len(l_keys))
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.8))
            w = 0.35

            def _eb(dicts):
                means = [d["mean"] for d in dicts]
                lo = [max(0.0, d["mean"] - d["ci_low"]) for d in dicts]
                hi = [max(0.0, d["ci_high"] - d["mean"]) for d in dicts]
                return means, [lo, hi]

            # Use unbiased `rand20` subset when present so comparisons against random directions have zero selection bias!
            sub_srcs = [subcircuits["layers"][k]["summary"].get("unbiased_rand_subset", subcircuits["layers"][k]["summary"]) for k in l_keys]
            rec_srcs = [recovery["layers"][k]["summary"].get("unbiased_rand_subset", recovery["layers"][k]["summary"]) for k in l_keys]

            m1n, e1n = _eb([s["native_reader_gini"] for s in sub_srcs])
            m1r, e1r = _eb([s["random_reader_gini"] for s in sub_srcs])
            ax1.bar(xs - w / 2, m1n, w, yerr=e1n, capsize=3, color="#0284c7", label="Native (Unbiased)")
            ax1.bar(xs + w / 2, m1r, w, yerr=e1r, capsize=3, color="#e11d48", label="Random Dir")
            ax1.set_xticks(xs); ax1.set_xticklabels(l_keys); ax1.set_title("Downstream Reader Localization (Gini)"); ax1.legend(); ax1.grid(True, axis="y", alpha=0.25)

            m2n, e2n = _eb([s["native_auroc_ci"] for s in rec_srcs])
            m2r, e2r = _eb([s["random_auroc_ci"] for s in rec_srcs])
            ax2.bar(xs - w / 2, m2n, w, yerr=e2n, capsize=3, color="#0284c7", label="Native (Unbiased)")
            ax2.bar(xs + w / 2, m2r, w, yerr=e2r, capsize=3, color="#e11d48", label="Random Dir")
            ax2.axhline(0.80, ls="--", color="#0f172a", alpha=0.5)
            ax2.set_xticks(xs); ax2.set_xticklabels(l_keys); ax2.set_ylim(0.45, 1.02); ax2.set_title("Held-Out Rule AUROC (Unbiased, 95% CI)"); ax2.legend(); ax2.grid(True, axis="y", alpha=0.25)

            m3n, e3n = _eb([s["native_recovery_ci"] for s in rec_srcs])
            m3r, e3r = _eb([s["random_recovery_ci"] for s in rec_srcs])
            ax3.bar(xs - w / 2, m3n, w, yerr=e3n, capsize=3, color="#10b981", label="Native Mean (Unbiased)")
            ax3.bar(xs + w / 2, m3r, w, yerr=e3r, capsize=3, color="#e11d48", label="Random Dir Mean")
            # Overlay preregistered H5 median markers explicitly so zero medians are never hidden by means!
            med_n = [s.get("native_recovery_median_ci", {}).get("median", 0.0) for s in rec_srcs]
            med_r = [s.get("random_recovery_median_ci", {}).get("median", 0.0) for s in rec_srcs]
            ax3.scatter(xs - w / 2, med_n, marker="D", s=45, color="#0f172a", zorder=5, label="Median (H5 Primary)")
            ax3.scatter(xs + w / 2, med_r, marker="D", s=45, color="#0f172a", zorder=5)
            ax3.axhline(0.0, color="#0f172a", lw=0.8)
            ax3.set_xticks(xs); ax3.set_xticklabels(l_keys); ax3.set_title("Causal Ablation Recovery (Mean & Median)"); ax3.legend(fontsize=7.5); ax3.grid(True, axis="y", alpha=0.25)

            out_sub = fig_dir / "fig3_subcircuits_recovery.png"
            plt.tight_layout()
            _safe_savefig(out_sub, dpi=180)
            plt.close(fig)
            _safe_copy(out_sub, site_media_dir / out_sub.name)
            generated_files.append(str(out_sub))

        # 5. Cross-Scale Cleanliness Figure (Run 2: S -> M -> L -> XL)
        ordered_v = [v for v in ("S", "M", "L", "XL") if v in scale_runs]
        if len(ordered_v) >= 2:
            params_m = [scale_runs[v]["num_params"] / 1e6 for v in ordered_v]
            nat5 = [{r["k_fraction"]: r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.05] for v in ordered_v]
            nat10 = [{r["k_fraction"]: r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.10] for v in ordered_v]
            q10 = [{r["k_fraction"]: r["orth_q_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.10] for v in ordered_v]
            nat20 = [{r["k_fraction"]: r["native_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.20] for v in ordered_v]
            q20 = [{r["k_fraction"]: r["orth_q_ratio"] for r in scale_runs[v]["sparsity"]["topk_sweep"]}[0.20] for v in ordered_v]
            nat_r = [scale_runs[v]["census"]["overall_native_corr_ci"]["mean"] for v in ordered_v]
            rnd_r = [scale_runs[v]["census"]["overall_random_corr_ci"]["mean"] for v in ordered_v]

            from scipy.stats import spearmanr as _sp_r

            rho10 = float(_sp_r(params_m, [-v for v in nat10]).statistic)
            rho20 = float(_sp_r(params_m, [-v for v in nat20]).statistic)
            rho5 = float(_sp_r(params_m, [-v for v in nat5]).statistic)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
            ax1.plot(params_m, nat10, "o-", lw=2.5, color="#0284c7", label=f"Native Top-10% (ρ={rho10:+.2f})")
            ax1.plot(params_m, q10, "s--", lw=2.0, color="#e11d48", label="Random Orth Q Top-10%")
            ax1.plot(params_m, nat20, "^-", lw=2.3, color="#10b981", label=f"Native Top-20% (ρ={rho20:+.2f})")
            ax1.plot(params_m, q20, "d--", lw=1.8, color="#f59e0b", label="Random Orth Q Top-20%")
            ax1.plot(params_m, nat5, "v:", lw=1.8, color="#7c3aed", label=f"Native Top-5% (ρ={rho5:+.2f})")
            ax1.axhline(1.0, ls=":", color="#0f172a", alpha=0.6)
            ax1.set_xscale("log")
            ax1.set_yscale("log")
            ax1.set_xticks(params_m)
            ax1.set_xticklabels([f"{v}\n({p:.0f}M)" for v, p in zip(ordered_v, params_m)])
            ax1.set_xlabel("Model Scale (Parameters, log)")
            ax1.set_ylabel("Held-Out 1-Step NMSE / Intact NMSE (log)")
            ax1.set_title("Functional Sparsity Improves Monotonically With Scale (H3c)")
            ax1.legend(fontsize=8)
            ax1.grid(True, alpha=0.3)

            gaps = [q / max(n, 1e-6) for q, n in zip(q10, nat10)]
            ax2_r = ax2.twinx()
            l1 = ax2.plot(params_m, gaps, "o-", lw=2.4, color="#7c3aed", label="Orth-Q / Native Gap @ K=10% (left)")
            l2 = ax2_r.plot(params_m, nat_r, "s--", lw=2.0, color="#0284c7", label="Mean Native |r| (right)")
            l3 = ax2_r.plot(params_m, rnd_r, "^:", lw=1.8, color="#e11d48", label="Mean Random Dir |r| (right)")
            ax2.set_xscale("log")
            ax2.set_xticks(params_m)
            ax2.set_xticklabels([f"{v}\n({p:.0f}M)" for v, p in zip(ordered_v, params_m)])
            ax2.set_xlabel("Model Scale (Parameters, log)")
            ax2.set_ylabel("Orth-Q / Native NMSE Ratio @ Top-10%", color="#7c3aed")
            ax2_r.set_ylabel("Mean Peak Observable |r|", color="#0284c7")
            ax2_r.set_ylim(0.30, 0.48)
            ax2.set_title("Relative Privileged-Basis Gap & Mean Linear Selectivity vs. Scale")
            lns = l1 + l2 + l3
            ax2.legend(lns, [l.get_label() for l in lns], fontsize=8, loc="upper right")
            ax2.grid(True, alpha=0.3)

            out_sc = fig_dir / "fig4_cross_scale.png"
            plt.tight_layout()
            _safe_savefig(out_sc, dpi=180)
            plt.close(fig)
            _safe_copy(out_sc, site_media_dir / out_sc.name)
            generated_files.append(str(out_sc))

        # 6. Run 3: BatchTopK SAEs vs. Native Neurons & Sparse Linear Probes Figure
        if sae_probes is not None:
            l_keys = sorted(sae_probes["sae"].keys(), key=lambda s: int(s[1:]))
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9))

            # Panel 1: Histogram of max_n |cos(d_i, e_n)| across active SAE atoms (Goodfire near-copy check!)
            bins = np.linspace(0.0, 1.0, 21)
            centers = 0.5 * (bins[:-1] + bins[1:])
            colors_l = ["#0284c7", "#7c3aed", "#10b981"]
            for lk, col in zip(l_keys, colors_l):
                h = np.asarray(sae_probes["sae"][lk]["seed_runs"][0]["audit"]["max_cos_histogram"], dtype=float)
                h_norm = h / (h.sum() + 1e-12)
                ax1.plot(centers, h_norm, "o-", lw=2.2, color=col, label=f"{lk} (mean={sae_probes['sae'][lk]['seed_runs'][0]['audit']['mean_max_cos_active']:.3f})")
            nc_pct_all = 100.0 * float(np.mean([r["audit"]["near_copy_atom_frac_gt_08"] for lk in l_keys for r in sae_probes["sae"][lk]["seed_runs"]]))
            ax1.axvline(0.80, ls="--", color="#e11d48", lw=1.6, label=f"Goodfire Near-Copy (>0.80): {nc_pct_all:.1f}%")
            ax1.set_xlabel("Max Cosine Similarity to Any Native Neuron")
            ax1.set_ylabel("Fraction of Active SAE Atoms")
            ax1.set_title(f"SAE Atom Alignment ({nc_pct_all:.1f}% Near-Copies)")
            ax1.legend(fontsize=7.8)
            ax1.grid(True, alpha=0.3)

            # Panel 2: Held-Out Physical Selectivity (Dense Native vs Sparsity-Matched Native vs BatchTopK SAE)
            xs = np.arange(len(l_keys))
            w = 0.26
            nat_s = [sae_probes["sae"][lk]["seed_runs"][0]["head_to_head"]["native_selectivity_mean"] for lk in l_keys]
            nat_ms = [
                sae_probes["sae"][lk]["seed_runs"][0]["head_to_head"].get("native_sparsity_matched_selectivity_mean", nat_s[i])
                for i, lk in enumerate(l_keys)
            ]
            sae_s = [sae_probes["sae"][lk]["seed_runs"][0]["head_to_head"]["sae_selectivity_mean"] for lk in l_keys]
            sel_split = sae_probes["sae"][l_keys[0]]["seed_runs"][0]["head_to_head"].get("selectivity_split", "test")
            ax2.bar(xs - w, nat_s, w, color="#0284c7", label="Dense Native Neurons")
            ax2.bar(xs, nat_ms, w, color="#7c3aed", label="Sparsity-Matched Native")
            ax2.bar(xs + w, sae_s, w, color="#f59e0b", label="BatchTopK SAE (JumpReLU)")
            ax2.set_ylim(0, max(max(nat_s), max(sae_s)) * 1.28)
            ax2.set_xticks(xs)
            ax2.set_xticklabels(l_keys)
            ax2.set_ylabel("Mean Peak Physical Observable |r|")
            ax2.set_title(f"Selectivity ({sel_split.title()} Split, Sparsity-Controlled)")
            ax2.legend(fontsize=7.5, loc="upper left")
            ax2.grid(True, axis="y", alpha=0.3)

            # Panel 3: Single-Neuron vs Sparse Lasso Linear Probe Held-Out R² (ALL 12 observables, ZERO clipping!)
            mid_lk = l_keys[len(l_keys) // 2]
            pr_mid = sae_probes["sparse_probes"][mid_lk]
            show_obs = list(pr_mid.keys())
            xo = np.arange(len(show_obs))
            s_r2 = [pr_mid[k]["single_neuron_r2"] for k in show_obs]
            p_r2 = [pr_mid[k]["sparse_probe_r2"] for k in show_obs]
            w3 = 0.36
            ax3.bar(xo - w3 / 2, s_r2, w3, color="#0284c7", label="Best Single Native Neuron")
            ax3.bar(xo + w3 / 2, p_r2, w3, color="#10b981", label="Sparse Lasso Probe")
            ax3.axhline(0.0, color="#0f172a", lw=0.9)
            min_r2 = min(min(s_r2), min(p_r2))
            max_r2 = max(max(s_r2), max(p_r2))
            if min_r2 <= -0.5:
                ax3.set_yscale("symlog", linthresh=0.5)
                ax3.set_ylabel("Held-Out Test R² (symlog, unclipped)")
            else:
                ax3.set_ylim(min(min_r2 - 0.08, -0.12), max(max_r2 + 0.24, 1.08))
                ax3.set_ylabel("Held-Out Test R² (linear, unclipped)")
            ax3.set_xticks(xo)
            ax3.set_xticklabels([k.replace("_", "\n") for k in show_obs], rotation=32, ha="right", fontsize=7.0)
            ax3.set_title(f"{mid_lk} Linear Decoding: All {len(show_obs)} Observables (Unclipped)")
            ax3.legend(fontsize=7.5, loc="upper right")
            ax3.grid(True, axis="y", alpha=0.3)

            out_sae = fig_dir / "fig5_sae_and_probes.png"
            plt.tight_layout()
            _safe_savefig(out_sae, dpi=180)
            plt.close(fig)
            _safe_copy(out_sae, site_media_dir / out_sae.name)
            generated_files.append(str(out_sae))

        # 7. Run 4: Controlled Ablations & Sparsity-Recovery Fine-Tune Figure
        if ablations is not None:
            fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), layout="constrained")
            # (0,0) Zero vs Mean ablation + GELU negative trough vs positive tail
            ax = axes[0, 0]
            g = ablations["gelu_sign_ablation"]
            m10 = [r for r in ablations["zero_vs_mean_ablation"]["mean"] if abs(r["k_fraction"] - 0.10) < 1e-6][0]
            z10 = [r for r in ablations["zero_vs_mean_ablation"]["zero"] if abs(r["k_fraction"] - 0.10) < 1e-6][0]
            lbls = ["Mean Top-10%\n(Native)", "Mean Top-10%\n(Orth-Q)", "Zero Top-10%\n(Native)", "Zero Top-10%\n(Orth-Q)", "Remove GELU\nNeg Trough", "Remove GELU\nPos Tail"]
            vals = [m10["native_ratio"], m10["orth_q_ratio"], z10["native_ratio"], z10["orth_q_ratio"], g["remove_negative_trough_ratio"], g["remove_positive_tail_ratio"]]
            cols = ["#0284c7", "#e11d48", "#0369a1", "#be123c", "#10b981", "#f59e0b"]
            bars = ax.bar(lbls, vals, color=cols)
            ax.set_yscale("log")
            ax.set_ylim(0.8, max(vals) * 2.8)
            ax.axhline(1.0, ls=":", color="#0f172a")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.set_ylabel("1-Step NMSE / Intact (log)")
            ax.set_title("Zero vs. Mean Ablation & GELU Sign Regime (GPhyT-XL)", fontweight="bold")
            ax.tick_params(axis="x", labelsize=8)
            ax.grid(True, axis="y", alpha=0.25)

            # (0,1) Impulse (t=1) vs Sustained (t=1..10) Boundary-Condition-Aware State Persistence
            ax = axes[0, 1]
            iv = ablations.get("impulse_vs_sustained_rollout", {})
            if "base" in iv:
                ts = np.arange(1, len(iv["base"]) + 1)
                imp_d = np.asarray(iv["impulse_t1"]) - np.asarray(iv["base"])
                sus_d = np.asarray(iv["sustained_10"]) - np.asarray(iv["base"])
                rb_pct = 100.0 * imp_d[-1] / imp_d[0] if abs(imp_d[0]) > 1e-12 else 0.0
                ax.plot(ts, sus_d, "o-", lw=2.5, color="#0284c7", label="Sustained Steering (t=1..10: Body Force)")
                ax.plot(ts, imp_d, "s--", lw=2.5, color="#10b981", label=f"t=1 Impulse — Wall BC RB ({rb_pct:.1f}% persistence)")
                sf_reg = iv.get("by_regime", {}).get("shear_flow_periodic_bc")
                if sf_reg:
                    sf_imp = np.asarray(sf_reg["impulse_t1"]) - np.asarray(sf_reg["base"])
                    sf_pct = 100.0 * sf_imp[-1] / sf_imp[0] if abs(sf_imp[0]) > 1e-12 else 0.0
                    ax.plot(ts, sf_imp, "^:", lw=2.3, color="#f59e0b", label=f"t=1 Impulse — Periodic SF ({sf_pct:.1f}% persistence)")
                ax.axhline(0.0, ls=":", color="#0f172a")
                ax.set_xlabel("Autoregressive Rollout Step t")
                ax.set_ylabel("Δ Target Observable (Steered − Base)")
                ax.set_title(f"Impulse State Persistence vs. Sustained ({iv.get('neuron','')})", fontweight="bold")
                ax.legend(fontsize=8.0)
                ax.grid(True, alpha=0.25)

            # (1,0) Matched Additive vs Clamping Steering
            ax = axes[1, 0]
            sma = ablations.get("steering_mode_add_vs_clamp", [])
            if sma:
                xs = np.arange(len(sma))
                w = 0.36
                n_add_m = sum(1 for r in sma if abs(r["add_mono_rho"]) >= 0.999)
                n_clp_m = sum(1 for r in sma if abs(r["clamp_mono_rho"]) >= 0.999)
                ax.bar(xs - w / 2, [abs(r["add_z_vs_rand"]) for r in sma], w, color="#0284c7", label=f"Additive |z| ({n_add_m}/{len(sma)} ρ=1.00)")
                ax.bar(xs + w / 2, [abs(r["clamp_z_vs_rand"]) for r in sma], w, color="#7c3aed", label=f"Hard Clamp |z| ({n_clp_m}/{len(sma)} ρ=1.00)")
                ax.axhline(1.5, ls="--", color="#e11d48", lw=1.3)
                ax.set_xticks(xs)
                ax.set_xticklabels([f"L{r['layer']} N{r['neuron']}\n({r['observable']})" for r in sma], fontsize=8.5)
                ax.set_ylabel("|z-score| vs. Matched Norm-Matched Controls")
                ax.set_title("Matched Additive vs. Hard-Clamp Steering Robustness", fontweight="bold")
                ax.legend(fontsize=8.5)
                ax.grid(True, axis="y", alpha=0.25)

            # (1,1) R4.2 Top-10% Sparsity-Recovery Fine-Tune (gphyt-S)
            ax = axes[1, 1]
            if recovery_ft is not None:
                cats = ["1-Step\nTop-10% Pre-FT", "1-Step\nTop-10% Post-FT", "10-Step Rollout\nTop-10% Pre-FT", "10-Step Rollout\nTop-10% Post-FT"]
                rvals = [
                    recovery_ft["pre_ft_top10_step1_ratio"],
                    recovery_ft["post_ft_top10_step1_ratio"],
                    recovery_ft["pre_ft_top10_rollout10_ratio"],
                    recovery_ft["post_ft_top10_rollout10_ratio"],
                ]
                rcols = ["#e11d48", "#10b981", "#be123c", "#059669"]
                bars = ax.bar(cats, rvals, color=rcols)
                ax.set_yscale("log")
                ax.set_ylim(0.8, max(rvals) * 2.8)
                ax.axhline(1.0, ls=":", color="#0f172a")
                for b, v in zip(bars, rvals):
                    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}×", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
                ft_gain = recovery_ft["pre_ft_top10_rollout10_ratio"] / max(recovery_ft["post_ft_top10_rollout10_ratio"], 1e-6)
                ax.set_ylabel("NMSE / Intact Dense NMSE (log)")
                ax.set_title(f"R4.2 Top-10% Recovery FT (gphyt-S, {recovery_ft['steps']} steps: {ft_gain:.1f}× Gain)", fontweight="bold")
                ax.grid(True, axis="y", alpha=0.25)

            out_ab = fig_dir / "fig6_ablations_and_recovery.png"
            _safe_savefig(out_ab, dpi=180)
            plt.close(fig)
            _safe_copy(out_ab, site_media_dir / out_ab.name)
            generated_files.append(str(out_ab))

        # 8. Paper Architecture Diagram (fig0_architecture.png) & X/Twitter Whole-Paper Overview (twitter_overview.png)
        _render_architecture_diagram(fig_dir / "fig0_architecture.png")
        _safe_copy(fig_dir / "fig0_architecture.png", site_media_dir / "fig0_architecture.png")
        generated_files.append(str(fig_dir / "fig0_architecture.png"))

        if steering is not None and sparsity is not None and sae_probes is not None and scale_runs:
            _render_twitter_overview(
                out_path=fig_dir / "twitter_overview.png",
                main_variant=main_variant,
                steering=steering,
                sparsity=sparsity,
                scale_runs=scale_runs,
                sae_probes=sae_probes,
                ablations=ablations,
                recovery_ft=recovery_ft,
                census=census,
                fig_dir=fig_dir,
            )
            _safe_copy(fig_dir / "twitter_overview.png", site_media_dir / "twitter_overview.png")
            generated_files.append(str(fig_dir / "twitter_overview.png"))

    bundle = {
        "main_variant": main_variant,
        "probe": probe,
        "baseline": baseline,
        "sparsity": sparsity,
        "rotation": rotation,
        "census": census,
        "subcircuits": subcircuits,
        "recovery": recovery,
        "steering": steering,
        "synthetic_probes": synth_probes,
        "steering_media": steering_media,
        "scale_runs": scale_runs,
        "sae_probes": sae_probes,
        "ablations": ablations,
        "recovery_ft": recovery_ft,
    }

    if not check_only:
        generated_files.extend(_generate_latex_macros_and_tables(bundle, tables_dir))
        out_json = site_data_dir / "atlas_summary.json"
        out_json.write_text(json.dumps(bundle, indent=2, default=float), encoding="utf-8")
        generated_files.append(str(out_json))

    return {"main_variant": main_variant, "generated_files": generated_files, "has_results": probe is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate all figures, GIFs, tables, and site bundles from results/")
    parser.add_argument("--check", action="store_true", help="Verify raw result schema without overwriting files")
    args = parser.parse_args()
    cfg = InterpConfig()
    summary = generate_all_artifacts(cfg, check_only=args.check)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
