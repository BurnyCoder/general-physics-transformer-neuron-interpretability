# Project Master Plan

**Last Updated:** 2026-12-05 (Post Independent Scientific Audit & Remediation)  
**Status:** **ALL STAGES COMPLETE (100% Including Independent Audit & Full Re-Execution)**  
**Repository:** [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)  
**Interactive Atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/)  
**Hugging Face Collection:** [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Objective

Test Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) hypotheses on the **General Physics Transformer (GPhyT)** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805))—locking **`GPhyT-XL` (`bfloat16`, 795.81M params, 2.334 GB peak VRAM)** as Main Model alongside cross-scale analysis (`S/M/L/XL`) across all 4 preregistered Well domains (42 real trajectories, 100% zero-shot OOD isolation of `turbulent_radiative_layer_2D`)—and discover & causally validate steerable native MLP neurons.

---

## Phased Execution Plan (Final Audited Status)

| Stage | Description | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Repo, `uv` Python 3.12 CUDA 12.8 environment, `D:\AI\gphyt-interp\` storage, vendored GPhyT code, GitHub repo, HF collection | `pyproject.toml`, `.env.example`, `third_party/General-Physics-Transformer/` | **Done (PR #1)** |
| **Stage 1** | Literature review, SoTA review, locked preregistration (`H1–H6`), planned run matrix, initial `README.md` & `docs/` — pushed before results | `reports/{literature-review,state-of-the-art-review,preregistration,planned-runs}.md`, `docs/architecture.md` | **Done (PR #2)** |
| **Stage 2** | Modular interpretability & steering engine (`src/gphyt_interp/`), CLI (`scripts/run_pipeline.py`), dashboard, artifact generator (`scripts/generate_artifacts.py`), TDD suite | `src/gphyt_interp/*.py`, `tests/test_*.py` | **Done (PRs #3–#4)** |
| **Stages 3–4 (Initial Execution)** | Initial Run 0, Exp 1A, Exp 1B, Run 2, Run 3, Run 4, initial paper, site, and HF archival | PRs #5–#11 (pre-audit baseline archived for Before-vs-After comparison) | **Done (PRs #5–#11)** |
| **Stage 5 (Independent Scientific Audit & Full Remediation)** | Independent audit uncovered 21 methodological, leakage, statistical, physics, SAE, and citation defects. Downloaded 4th preregistered Well dataset (`euler_multi_quadrants_openBC` with $\mathbf{u}=\mathbf{m}/\rho$); enforced 100% OOD TRL isolation across all phases; expanded tests to `17/17`; re-executed Run 0, Run 1A-v2 (`M=100` controls, Shapiro–Wilk, `m=25` signed C5), Run 1B-v2 ($N=18$, real midpoint PCA rollout, `n_null=1000` $SO(d)$, Spearman/purity, unbiased `rand20` MWU + post-GELU random Jacobian), Run 2-v2 (`S–XL`), Run 3-v2 (12 JumpReLU BatchTopK SAEs @ `32,768` tokens / `1,200` steps + sparsity-matched selectivity + gradient H2H steering + 12-obs probes), and Run 4-v2 (matched Add/Clamp, dual wall-BC vs. periodic-BC impulse, reproducible `GPhyT-S` R4.2 FT); rebuilt all figures, tables, macros, `site/`, `paper.pdf`, docs, and audit report; synced GitHub & HF | [`independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md), refreshed `results/*.json`, `reports/paper.pdf`, `README.md`, `site/`, HF v2 SAEs | **Done (Final Audit PR)** |
