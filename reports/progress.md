# Research Progress Log

**Last Updated:** 2026-12-04 19:15 CET  
**Completion Estimate:** ~12% overall (Stage 0 complete, Stage 1 pre-results documentation completing)

---

## Current Status

- **Done**:
  - Verified hardware (NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB VRAM, CUDA 13.4; ~115 GB free on `D:`).
  - Audited official GPhyT source code (`FloWsnr/General-Physics-Transformer`) confirming dense GELU MLPs (`Linear -> GELU -> Linear`), 512 spatiotemporal tokens (`4×16×8`), 5 unified channels `[pressure, density, temperature, vel_x, vel_y]`, linear tokenizer/detokenizer, and 4 official HF checkpoints (`gphyt-S` 30.6 MB, `gphyt-M` 425.8 MB, `gphyt-L` 1.47 GB, `gphyt-XL` 3.04 GB).
  - Read Goodfire's full Markdown methodology papers (`already-clean.goodfire.com/essay.md` and `goodfire.com/research/neurons-as-an-interpretable-basis/article.md`) and surveyed 2025–2026 physics mechanistic interpretability papers (`arXiv:2606.11657`, `arXiv:2609.07061`, `arXiv:2509.03738`, `arXiv:2607.01336`).
  - Initialized `uv` Python 3.12 project, external storage under `D:\AI\gphyt-interp\`, vendored official GPhyT code, created public GitHub repo and Hugging Face collection, pushed Stage 0 to `main`.
- **In Progress**:
  - Background `uv sync` installing PyTorch CUDA 12.8 and scientific stack into `.venv`.
  - Finalizing Stage 1 literature review, SoTA review, locked preregistration, planned runs matrix, documentation, and pre-results `README.md` on branch `docs/literature-preregistration` (to be audited and merged BEFORE any code execution or model runs).
- **Not Done Yet / Planned Next**:
  - Stage 2: Implement modular `src/gphyt_interp/` codebase, live dashboard, deterministic artifact generator, and TDD test suite (`tests/`), push via PR before running any models.
  - Stage 3: Run 0 (VRAM probe locking `gphyt-XL` bf16 target vs. `gphyt-L` + baseline MSE check) $\to$ Run 1 (Main Model 3-pillar interpretability + steering) $\to$ Run 2 (Cross-scale S/M/L/XL) $\to$ Run 3 (BatchTopK SAEs + Sparse Linear Probes) $\to$ Run 4 (Ablations + optional sparsity recovery fine-tune).
  - Stage 4: Publication paper (`reports/paper.pdf`), interactive GitHub Pages Neuron Atlas UI, and final independent NeurIPS-style red-team audit.

## Positive & Negative Results So Far

- *No experimental results exist yet (pre-registration stage).* All hypotheses and falsification thresholds are locked in [preregistration.md](preregistration.md) before any model inference.

## Completed vs. Current vs. Planned Runs

- **Completed**: None (preregistration phase).
- **Current**: None (environment sync & pre-results literature/preregistration push).
- **Planned**: Full run matrix R0.1–R4.2 documented in [planned-runs.md](planned-runs.md).
