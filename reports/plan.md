# Project Master Plan

**Last Updated:** 2026-12-05  
**Status:** **ALL STAGES COMPLETE (100%)**  
**Repository:** [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)  
**Interactive Atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/)  
**Hugging Face Collection:** [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Objective

Test Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) hypotheses on the **General Physics Transformer (GPhyT)** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805))—selecting the **largest model checkpoint that fits cleanly on our local RTX 5070 8 GB GPU (`GPhyT-XL` in `bfloat16`, 795.81M params, 2.334 GB peak VRAM)** as the Main Model, with full cross-scale analysis across `S/M/L/XL`—and discover & causally validate native MLP neurons that produce coherent, physically verifiable effects when steered.

---

## Phased Execution Plan (Final Status)

| Stage | Description | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Repo, `uv` Python 3.12 CUDA 12.8 environment, `D:\AI\gphyt-interp\` storage, vendored GPhyT code, GitHub repo, HF collection | `pyproject.toml`, `.env.example`, `third_party/General-Physics-Transformer/` | **Done (PR #1)** |
| **Stage 1** | Literature review, SoTA review, locked preregistration (`H1–H6`), planned run matrix, initial `README.md` & `docs/` — **pushed BEFORE any results exist** | `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `docs/architecture.md` | **Done (PR #2)** |
| **Stage 2** | Modular interpretability & steering engine (`src/gphyt_interp/`), CLI wrapper (`scripts/run_pipeline.py`), live metrics dashboard, artifact generator (`scripts/generate_artifacts.py`), TDD suite (`13/13` passing) — **pushed BEFORE running models** | `src/gphyt_interp/*.py`, `tests/test_*.py`, passing `pytest` & `ruff` | **Done (PRs #3–#4)** |
| **Stage 3A (Run 0)** | Download all 4 checkpoints (`S, M, L, XL`) & 32 Well trajectories to `D:\AI`; benchmark RTX 5070 VRAM to lock **`GPhyT-XL`** (`2.334 GB`); verify 3-domain baseline MSE vs. persistence | `results/run0_vram_probe.json`, `results/run0_baseline_mse.json`, `reports/experiments/run0_vram_baseline/` | **Done (PR #5)** |
| **Stage 3B (Exp 1A — FIRST EXP)** | **Find & Causally Steer Native Physics Neurons** on `GPhyT-XL`: all-layer gradient screening $\to$ Validation freeze (21 neurons) $\to$ Held-Out ID + zero-shot OOD (`TRL`) + analytical PDEs ($M=30$ controls, spatial patching, rollouts, counterfactual patching) | `results/run1_steering_verified_XL.json`, 6-panel cards & GIFs, `reports/experiments/run1a_steering/`, `reports/reviews/audit-exp1a.md`, HF dataset upload | **Done (PR #6, H6 Confirmed)** |
| **Stage 3C (Exp 1B)** | `GPhyT-XL` Goodfire "Already Clean" pillars: 1-step & 10-step Sparsity/Privileged Basis (Top-$K$, weak-band, Orth-$Q$, PCA), Cayley rotation, 163,840-neuron census + Direct Field Lens, Linearized-LN Taylor Subcircuits/Leiden Modes, Held-Out AUROC & Recovery Score | `results/run1_{sparsity,rotation,census,subcircuits,eval_recovery}_XL.json`, `reports/experiments/run1b_clean/`, `reports/reviews/audit-phase1.md` | **Done (PR #7)** |
| **Stage 3D (Run 2)** | 100× Cross-scale comparison across `S` (`7.99M`), `M` (`111.60M`), `L` (`384.89M`), `XL` (`795.81M`) testing Goodfire's scale-cleanliness law (`H3c`) | `results/run2_scale_{S,M,L,XL}.json`, `reports/experiments/run2_cross_scale/` | **Done (PR #8, H3c Confirmed)** |
| **Stage 3E (Run 3)** | Trained baselines: 12 multi-seed BatchTopK SAEs (`L6, L16, L27` × 3 seeds + $k \in \{16, 32, 64\}$) + near-copy & unique-direction ablation + $L_1$ Lasso Sparse Linear Probes + head-to-head steering + HF model repo upload | `results/run3_sae_probes_XL.json`, `BurnyCoder/gphyt-xl-batchtopk-saes`, `reports/experiments/run3_sae_probes/`, `reports/reviews/audit-phase2.md` | **Done (PR #9, H4 Audited)** |
| **Stage 3F (Run 4)** | Controlled ablations (zero vs. mean, GELU positive tail vs. negative trough, hard clamping vs. additive, pair circuits, impulse vs. sustained momentum conservation, and 120-step Top-10% recovery fine-tune on `GPhyT-S`) | `results/run4_ablations_XL.json`, `results/run4_recovery_finetune_S.json`, `reports/experiments/run4_ablations/` | **Done (PR #10)** |
| **Stage 4** | Deterministic macro/table/figure regeneration (`scripts/generate_artifacts.py` — zero hand-typed numbers), X/Twitter summary diagram, interactive GitHub Pages Neuron Atlas (`site/`), 21-page NeurIPS/arXiv paper (`reports/paper.pdf`), `reports/summary.md`, updated `README.md` & experiment logs, final independent red-team audit, and HF sync | `reports/paper.pdf`, `reports/paper.tex`, `reports/summary.md`, `reports/tables/tab_*.tex`, `reports/figures/twitter_overview.png`, `site/`, `reports/reviews/final-audit.md` | **Done (PR #11)** |
