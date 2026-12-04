# Research Progress Log

**Last Updated:** 2026-12-04 21:22 CET  
**Completion Estimate:** ~30% overall (Stages 0–2 & Run 0 complete; Experiment 1A launching next)

---

## Current Status

- **Done**:
  - **Stage 0–1 (Environment, Literature Review, Locked Preregistration)**: Merged PR #1 (`4538858`) BEFORE any model execution; public GitHub repo (`BurnyCoder/general-physics-transformer-neuron-interpretability`), GitHub Pages workflow, and Hugging Face collection (`BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c`) active.
  - **Stage 2 (Core Modular Codebase, TDD Suite, Interactive Site & Artifact Generator)**: Merged PRs #2, #3, #4; 13/13 `pytest` tests passing, `ruff` clean (`exit 0`), live metrics dashboard running at `http://127.0.0.1:8765`.
  - **Run 0 (Hardware VRAM Lock & 3-Domain Baseline Verification)**:
    - Locked **`gphyt-XL` (`bfloat16`, 795.81M params, 32 layers, 163,840 MLP neurons)** as our **Main Model** (**2.334 GB peak VRAM** on full 32-layer gradient attribution, 1.527 GB forward, 1.539 GB 25-step rollout; well under 7.2 GB cap).
    - Verified official intact baseline MSE beating persistence on all 3 Well domains (`rayleigh_benard`: `0.085×` persistence; `shear_flow`: `0.124×` persistence; zero-shot OOD `turbulent_radiative_layer_2D`: `0.850×` persistence).
    - Downloaded `gphyt-XL.pth` (3.04 GB), `gphyt-S.pth` (30.6 MB), and `gphyt-M.pth` (425.8 MB).
  - **Pre-Experiment 1A Methodological Audit**: Fixed zero-shot OOD separation, cross-dataset trajectory ID uniqueness, strict H6 controls (C1–C5), 10-step rollout loop, GPU-accelerated PCA `eigh`, and batched steering validation (`B=4`).
- **In Progress**:
  - Background downloads: `gphyt-L.pth` (1.47 GB, ~45% done) and additional Well trajectories (all 9 `turbulent_radiative_layer_2D` test files + additional `rayleigh_benard` and `shear_flow` physical regimes for high trajectory-level statistical power).
  - Preparing to commit & merge Run 0 + steering rigor upgrades and launch **Experiment 1A (FIRST EXPERIMENT): Finding & Causally Validating Steerable Native Neurons on `gphyt-XL`**.
- **Not Done Yet / Planned Next**:
  - **Experiment 1A (`run1_steer`, ~8–12 min GPU)**: Full 32-layer gradient screening across 163,840 `gphyt-XL` neurons, Validation shortlisting (top overall + top deep-interior `L4..L27` per observable), strict H6 Held-Out Test & Zero-Shot OOD validation ($M=30$ norm-matched controls), controlled analytical PDE counterfactual probes, animated steering GIFs & 6-panel cards, independent audit.
  - **Experiment 1B (`run1_clean`, ~20–30 min GPU)**: Goodfire "Already Clean" pillars on `gphyt-XL` (1-step & 10-step Top-$K$ / percentile-band sparsity vs Orthogonal $Q$ / PCA / Random-$K$ / Complement, Cayley rotational recovery, 163,840-neuron census, Taylor LayerNorm subcircuits & Leiden modes, held-out Detection AUROC & Causal Ablation-Damage Recovery).
  - **Run 2 (Cross-Scale Cleanliness)**: `gphyt-S`, `gphyt-M`, `gphyt-L` vs `gphyt-XL` (H3c).
  - **Run 3 (Trained Baselines & HF Upload)**: Multi-seed BatchTopK SAEs + Sparse Linear Probes (`arXiv:2606.11657`), head-to-head steering & Goodfire near-copy check (H4); upload SAEs, probes, and Neuron Atlas dataset to Hugging Face collection.
  - **Run 4 (Controlled Ablations & Rollout Recovery)**: Zero vs mean ablation, GELU sign split, clamp vs add, single-neuron vs circuit steering, lightweight Top-10% recovery check.
  - **Stage 4 (Paper & Final Audit)**: Compile arXiv/NeurIPS LaTeX PDF (`reports/paper.pdf`), X/Twitter whole-paper overview figure, polished GitHub Pages UI, and final independent red-team audit.

## Positive & Negative Results So Far

- **Positive (Run 0 + Pilot)**:
  - `gphyt-XL` fits on 8 GB RTX 5070 in `bfloat16` at just **2.334 GB peak VRAM** (3.4× under hardware budget).
  - `transpose_if_wider=True` + `zscore` yields **20× lower 1-step MSE** and **22× lower 10-step MSE** on `shear_flow` vs unaligned axes, and beats persistence cleanly across all 3 Well domains.
  - Exploratory pilot on `turbulent_radiative_layer_2D` revealed preliminary steerable candidates across both late-layer local writers (`L31 N4823` `vel_x`, `L31 N3388` `vorticity`) and a deep interior circuit neuron (`L22 N2813` `temporal_rate`), motivating our formal confirmatory Experiment 1A on In-Distribution splits + Zero-Shot OOD transfer.
- **Negative / Cautionary (Run 0)**:
  - Per-sample `instance` normalization fails catastrophically on `rayleigh_benard` rollouts (`10-step MSE = 769.7` vs `0.0154` for `zscore`).
  - Raw HDF5 spatial orientation without aligning the long axis to GPhyT's `256` $x$-axis degrades `shear_flow` worse than persistence (`3.679×` persistence MSE).

## Completed vs. Current vs. Planned Runs

- **Completed**: **Run 0** (`run0_vram_probe.json`, `run0_baseline_mse.json`) + Exploratory Pilot (`pilot_xl_steering.json`).
- **Current**: Committing Run 0 & rigor upgrades before launching **Experiment 1A (`run1_steer`)** on `gphyt-XL`.
- **Planned**: Experiment 1A (`run1_steer`) $\to$ Experiment 1B (`run1_clean`) $\to$ Run 2 (`S`, `M`, `L` scale sweep) $\to$ Run 3 (3-seed BatchTopK SAEs + Sparse Probes + HF upload) $\to$ Run 4 (Controlled ablations & recovery) $\to$ Stage 4 (LaTeX PDF paper + GitHub Pages + final audit).
