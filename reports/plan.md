# Project Master Plan

**Last Updated:** 2026-12-04  
**Repository:** [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)  
**Hugging Face Collection:** [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Objective

Test Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) hypotheses on the **General Physics Transformer (GPhyT)** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805))—selecting the **largest model checkpoint that fits cleanly on our local RTX 5070 8 GB GPU (`gphyt-XL` target in `bfloat16`, fallback `gphyt-L`) as the Main Model**, with full cross-scale analysis across `S/M/L/XL`—and discover & causally validate native MLP neurons that produce coherent, physically verifiable effects when steered.

---

## Phased Execution Plan

| Stage | Description | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Repo, `uv` Python 3.12 CUDA 12.8 environment, `D:\AI\gphyt-interp\` storage, vendored GPhyT code, GitHub repo, HF collection | `pyproject.toml`, `.env.example`, `third_party/General-Physics-Transformer/` | **Done** (`.venv` sync completing) |
| **Stage 1** | Literature review, SoTA review, locked preregistration, planned run matrix, initial `README.md` & `docs/` — **pushed BEFORE any results exist** | `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `README.md`, `docs/architecture.md` | **In Progress** |
| **Stage 2** | Modular interpretability & steering engine (`src/gphyt_interp/`), CLI wrapper (`scripts/run_pipeline.py`), live metrics dashboard, artifact generator (`scripts/generate_artifacts.py`), TDD suite (`tests/`) — **pushed BEFORE running models** | `src/gphyt_interp/*.py`, `tests/test_*.py`, passing `pytest` | Pending |
| **Stage 3A (Run 0)** | Download checkpoints & curated Well test splits to `D:\AI`; benchmark VRAM on `gphyt-XL`/`L`/`M`/`S` to lock Main Model; verify baseline 1-step & rollout MSE against `arXiv:2509.13805` | `results/run0_vram_probe.json`, `results/run0_baseline_mse.json` | Pending |
| **Stage 3B (Run 1)** | Main Model full 3-pillar interpretability (Sparsity & Privileged Basis + Census/Direct Field Lens/Subcircuits/Recovery + Gradient Screening & Causal Single-Neuron Steering with $M=30$ norm-matched controls & zero-shot OOD rollouts) | `results/run1_*.json`, `reports/experiments/run1_main/`, `reports/reviews/audit-phase1.md` | Pending |
| **Stage 3C (Run 2)** | Cross-scale comparison across `S`, `M`, `L`, `XL` testing Goodfire's scale-cleanliness hypothesis | `results/run2_scale_*.json`, `reports/experiments/run2_scale/` | Pending |
| **Stage 3D (Run 3)** | Trained baselines: multi-seed BatchTopK SAEs (early/mid/late layers) + hyperparameter sweep + live dashboard + Goodfire near-copy & unique-direction ablation + Sparse Linear Probes + HF collection upload | `results/run3_*.json`, HF model/dataset repos, `reports/reviews/audit-phase2.md` | Pending |
| **Stage 3E (Run 4)** | Ablations (zero vs. mean, GELU positive vs. negative trough, additive vs. clamp, impulse vs. sustained rollout, single neuron vs. circuit, input derivatives, optional sparsity-recovery fine-tune) | `results/run4_*.json`, `reports/experiments/run4_ablations/` | Pending |
| **Stage 4** | Deterministic figure/table regeneration (`scripts/generate_artifacts.py`), X/Twitter summary diagram, interactive GitHub Pages Neuron Atlas & Steering Playground (`site/`), NeurIPS/arXiv paper (`reports/paper.pdf`), `reports/summary.md`, final independent red-team audit | `reports/paper.pdf`, `reports/summary.md`, `site/`, `reports/reviews/final-audit.md` | Pending |
