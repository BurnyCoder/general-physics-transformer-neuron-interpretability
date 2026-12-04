# Cumulative Scientific & Engineering Learnings

**Last Updated:** 2026-12-04

This log records insights gained from literature review, architectural audits, debugging, negative results, and experimental iterations. Per-experiment learning logs will also be placed under `reports/experiments/<run_id>/learnings.md`.

---

## Stage 0 & Stage 1 Learnings (Literature & Codebase Audit)

1. **Critical Architectural Difference — Dense GELU vs. Gated SwiGLU**:
   - Inspecting `third_party/General-Physics-Transformer/gphyt/models/transformer/attention.py` revealed that GPhyT's `MLP` is a standard `Linear(d, 4d) -> GELU -> Linear(4d, d)` network with pre-norm `nn.LayerNorm`, **not** a gated `RMSNorm + SwiGLU` architecture like Goodfire's Qwen3.6-35B-A3B.
   - **Implication**: Goodfire's two-lane (`gate`, `up`) symmetric positive/negative pole decomposition must be faithfully adapted to a single-lane `LayerNorm` linearized Jacobian (including the mean-centering projection $P = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$) and asymmetric GELU activation (unbounded positive tail vs. bounded negative trough $\ge -0.17$). We explicitly designed a unit test to verify Taylor decomposition exactness to `< 1e-5` and an ablation separating the positive tail from the negative trough.

2. **512-Token Sequence Budget Enables `gphyt-XL` on 8 GB VRAM**:
   - Inspecting `gphyt/train/train.yml` and `model.py` showed `img_size=[4, 256, 128]` and `patch_size=[1, 16, 16]`, yielding only $4 \times 16 \times 8 = 512$ spatiotemporal tokens per forward pass.
   - Even `gphyt-XL.pth` (3.04 GB in fp32) requires only ~1.52 GB for weights in `bfloat16`, making it realistic to evaluate `gphyt-XL` as our primary model on an 8 GB RTX 5070 Laptop GPU (verified deterministically in Run 0 before locking Main Model).

3. **Exact GPhyT Channel Layout & Active-Channel Masking**:
   - Inspecting `gphyt/train/model_eval.py` revealed `DATASET_FIELDS`, mapping the 5 unified channels `(0=pressure, 1=density, 2=temperature, 3=vel_x, 4=vel_y)` and showing which channels are active vs. zero-padded per dataset (`shear_flow`: `(0, 3, 4)`; `rayleigh_benard`, `euler_multi_quadrants_openBC`, `turbulent_radiative_layer_2D`: `(0, 1, 3, 4)`). Evaluating MSE only over active channels prevents artificial dilution from zero-padded channels.

4. **Dataset Storage Footprint Optimization**:
   - Auditing Hugging Face `polymathic-ai` test file sizes caught that `euler_multi_quadrants_openBC` `chunk_0` is 20.2 GB, whereas `chunk_40` is 5.05 GB, and `turbulent_radiative_layer_2D` test files are only 104 MB each. Selecting `chunk_40` plus 2 files each of `rayleigh_benard` (2.06 GB) and `shear_flow` (3.23 GB) plus 4 files of `turbulent_radiative_layer_2D` (0.42 GB) yields 4 rich physical domains (~10.8 GB total) cleanly stored on `D:\AI\gphyt-interp\data` without touching limited `C:` space.

5. **Physics Mech-Interp Literature Tension (Goodfire Optimism vs. Walrus Skepticism)**:
   - Goodfire (Oct/Nov 2026) found native neurons remarkably clean in LLMs/vision, whereas Rosenfeld & Sonnewald ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)) documented "murky physics" challenges (intermittent recruitment, solver-emulator divergence) in the Walrus continuum-dynamics model. Designing strong null controls (random orthogonal rotations, PCA, BatchTopK SAEs, norm-matched steering controls) ensures our findings are scientifically trustworthy whether GPhyT turns out "already clean," partially clean (dials in early layers, detectors in late layers), or predominantly distributed.
