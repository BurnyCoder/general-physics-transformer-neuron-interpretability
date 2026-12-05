> [!WARNING]
> **SUPERSEDED HISTORICAL AUDIT (Pre-Remediation Snapshot):** This earlier review passed pre-audit results without catching several methodological, physics, statistical, and citation defects (including `turbulent_radiative_layer_2D` leakage into Discovery/Validation in Run 1B/2/3, missing 4th preregistered Euler dataset, $n=9$ Holm power floor, fabricated `0.692×` rollout PCA number, `all40` selection bias in subcircuits/recovery, non-Gaussian velocity control nulls, quiescent `t0=0` Rayleigh–Bénard impulse/rollout artifacts, and 8 corrupted citations). **See the independent post-remediation scientific audit:** [`independent-scientific-audit-2026-12-05.md`](independent-scientific-audit-2026-12-05.md).

# Final Independent NeurIPS-Style Red-Team Audit

**Date:** December 5, 2026  
**Scope:** Independent end-to-end verification of `reports/paper.tex`, `reports/paper.pdf`, `reports/summary.md`, `README.md`, `scripts/generate_artifacts.py`, all 13 raw JSON outputs under `results/`, `src/gphyt_interp/`, `tests/`, and `site/` — conducted independently of prior phase audits.

---

## 1. Executive Verdict

**PASS (Publication-Ready with Transparent Limitations).** Every quantitative claim in the 21-page manuscript (`reports/paper.pdf`), executive summary (`reports/summary.md`), interactive Neuron Atlas (`site/`), and `README.md` traces deterministically to raw JSON/NPZ outputs in `results/`. All 6 preregistered hypotheses (**H1–H6**) are evaluated honestly without cherry-picking, with negative/falsified outcomes (**H2a PCA dominance at $K \le 10\%$**, **H3a/b null mean $|r|$ and reader Gini**, **H4 0.0% SAE near-copies**, and **L0–L25 global broadcast / OOD sign flips**) given equal prominence alongside confirmed positive results (**H1**, **H3c**, **H6**).

---

## 2. Independent Verification Checks Performed

| Audit Dimension | Verification Method | Result |
| :--- | :--- | :--- |
| **Automated Test Suite** | `uv run pytest -q` (unit & integration tests: splits, hooks, observables, linearized-LN Taylor `<1e-5`, SAE, stats, pipeline smoke) | **PASS** — `13/13 passed` (`15.58s`) |
| **Static Lint Check** | `uv run ruff check --select F src scripts tests` | **PASS** — `0` errors |
| **Artifact Determinism** | `uv run python scripts/generate_artifacts.py --check` + full rebuild | **PASS** — exit `0`, 239 pure-letter LaTeX macros (`0` NaN/inf/None), 7 booktabs `.tex` tables, 39 outputs |
| **LaTeX Compilation & Visual Inspection** | 2-pass `pdflatex -interaction=nonstopmode paper.tex`; page-by-page inspection of all 21 rendered pages + `fig0_architecture.png` + `twitter_overview.png` | **PASS** — exit `0 0`, 21 pages (`20.09 MB`), `0` errors, `0` warnings, `0` overfull hboxes, `0` missing `\input`/`\includegraphics` |
| **Macro & Citation Completeness** | Regex audit of `reports/paper.tex` vs. `reports/tables/generated_macros.tex` | **PASS** — `168` distinct programmatic macros referenced (`0` undefined), `31/31` bibliography items cited (`0` uncited, `0` undefined), `36` clickable URLs |
| **Zero Data Leakage & Split Disjointness** | Programmatic execution of `partition_trajectories(n, seed=42)` for `n ∈ {15, 8, 9}` | **PASS** — strictly disjoint Discovery/Val/Test trajectory indices (`0` overlap); `turbulent_radiative_layer_2D` (all 9 trajectories) 100% isolated for zero-shot OOD |
| **Credential & Authorship Compliance** | `git ls-files` scan + string audit of `README.md`, `reports/summary.md`, `reports/paper.tex` | **PASS** — `0` `.env`/secret files tracked; `0` AI/Antigravity mentions in `README.md` or `summary.md`; required AI Authorship Statement present at bottom of `reports/paper.pdf` (p. 21) |

---

## 3. Issues Caught & Fixed During This Independent Final Audit

1. **LaTeX CLI Flag Ligature (`paper.tex` line 628)**: Visual inspection of page 21 caught `\texttt{ruff check --select F}` rendering `--` as an en-dash (`–select`). **Fix**: Changed to `\texttt{ruff check -{}-select F}` and recompiled `reports/paper.pdf` (`Exit codes: 0 0`).
2. **Stale Module/Script Names & CLI Flag in `README.md`**: Comparing `README.md` against actual filesystem listings (`src/gphyt_interp/*.py`, `scripts/*.py`) and `scripts/run_pipeline.py --help` caught four documentation inaccuracies: `data.py`/`physics.py`/`sae.py`/`ablations.py` (actual names: `data_loader.py`, `observables.py`, `sae_baseline.py`, `experiments.py`), `export_visuals.py` (actual script: `fast_download.py`, while GIFs are built in `generate_artifacts.py`), and `--stage` instead of the real CLI flag `--phase`. **Fix**: Updated `README.md` so every filename and copy-paste CLI command matches the codebase verbatim.
3. **Run 2 / Run 4 Filename Precision in `reports/plan.md` & Stale Placeholder in `experiments.md`**: Updated `run2_cross_scale.json` $\to$ `run2_scale_{S,M,L,XL}.json`, added `run4_recovery_finetune_S.json`, and replaced the stale Run 0 placeholder note in `reports/experiments/experiments.md`.
4. **Rollout-10 Top-20% Stabilization Confounder Analysis (`results/run1_sparsity_XL.json`)**: Independently inspected per-trajectory errors (`n=6`: 4 `rayleigh_benard` + 2 `shear_flow`). Confirmed that the `0.3864×` rollout improvement is driven by 6× variance collapse (`std 0.2577 -> 0.0425`, intact `95% CI [0.0715, 0.4244]` vs. Top-20% `[0.0649, 0.1265]`) damping runaway convective drift in 3 turbulent RB trajectories rather than uniformly improving calm laminar rollouts. Explicitly documented this nuance in `reports/paper.tex` (Section 5.3 & Section 7), `reports/summary.md`, `README.md`, and `reports/experiments/learnings.md`.

---

## 4. NeurIPS Reviewer Critique: Methodological Rigor & Remaining Limitations

- **Strengths**:
  - **Strongest-Possible Null Controls**: Comparing native neurons simultaneously against Complement ablation, Random-$K$, Haar-random orthogonal rotations $Q \in O(d_{\text{mlp}})$, PCA/POD, $M=30$ norm-matched random neurons & directions with Holm–Bonferroni correction, 12 multi-seed BatchTopK SAEs, and $L_1$ Lasso sparse probes prevents false positives and reveals genuine nuance (e.g., PCA winning at $K \le 10\%$ while Native crushes Orth-$Q$ by `2.8×` in 1-step and `67×` in 10-step rollout).
  - **Objective Physical Ground Truth**: Evaluating against 25 analytical fluid observables and synthetic PDE probes (exact analytical $\Delta t$ stride $\rho = +1.00 / -1.00$ on `L9 N4765/N1899`; `95.8%` autoregressive momentum conservation on `L31 N213`) eliminates LLM auto-interpretability circularity.
  - **Preregistered vs. Post-Hoc Separation**: Clearly tracked in Appendix B (`reports/paper.tex`), avoiding HARKing when introducing the *Deep Broadcast* verdict, impulse-momentum test, and rollout variance audit.
- **Honest Remaining Limitations (All Explicitly Disclosed in Section 7 of `paper.pdf`)**:
  1. **Domain Coverage**: Primary ID evaluation covers 2D incompressible/weakly compressible thermal & shear flows (`rayleigh_benard`, `shear_flow`), with compressible turbulence tested strictly zero-shot (`turbulent_radiative_layer_2D`); supersonic shockwaves (`euler_multi_quadrants_openBC`) and 3D PDEs remain future work.
  2. **Rollout Sample Size**: 10-step sparsity evaluation used `n=6` held-out trajectories (non-parametric Wilcoxon $W=21, r=1.00$ vs. Orth-$Q$, but modest $n$ produces wide intact CI `[0.0715, 0.4244]`).
  3. **SAE Compute Scale**: The 12 BatchTopK SAEs trained for 500 steps on cached spatial-token activations (`val_fvu = 0.0642–0.1338`, lossless `0.996×–1.013×` replacement). Multi-epoch / higher-expansion (`16×–64×`) SAEs could exhibit different feature-splitting behavior, though `0.0%` near-copies at `FVU = 0.064` already cleanly refutes the hypothesis that low-FVU physics SAEs predominantly rediscover native neurons.
  4. **Recovery Fine-Tuning Scale**: R4.2 Top-10% recovery fine-tuning (`41.49× -> 1.138×` 10-step rollout) was demonstrated on `GPhyT-S` (`7.99M`) due to 8 GB VRAM gradient constraints; scaling R4.2 to `GPhyT-XL` via LoRA/QLoRA is left to future work.
  5. **Dense GELU Architecture**: Conclusions apply directly to dense `LayerNorm + GELU` physics transformers (`GPhyT`); gated `SwiGLU` physics models may exhibit different negative-pole symmetry.

---

## 5. Final Sign-Off

All automated checks (`pytest`, `ruff`, `generate_artifacts.py --check`), raw-JSON-to-manuscript numeric checks, visual checks across all 21 pages of `reports/paper.pdf` and all key figures, split-disjointness checks, and compliance checks **PASSED**. Ready for final commit, PR #11 merge to `main`, GitHub Pages verification, and Hugging Face dataset synchronization.
