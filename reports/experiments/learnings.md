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


---

## Run 0 & Experiment 1A Learnings (Hardware Lock, Preprocessing, & Causal Steering)

6. **`gphyt-XL` Fits Comfortably on 8 GB VRAM (2.334 GB Peak Attribution)**:
   - Freezing parameter gradients while keeping input `requires_grad_(True)` and calling `out.retain_grad()` on post-GELU activations ran full 32-layer exact gradient attribution across all 163,840 `gphyt-XL` neurons at just 2.334 GB peak VRAM in `bfloat16` (89 seconds across 16 windows).
7. **Spatial Axis Orientation & `zscore` Normalization Are Critical**:
   - `zscore` (`stats.yaml`) is mandatory (`instance` norm diverged to 10-step MSE `769.7` vs `0.0154` on `rayleigh_benard`).
   - Aligning wider native grids (`dim1 < dim2` $\to$ transpose + swap `vel_x <-> vel_y`) reduced `shear_flow` 1-step MSE by **20×** (`0.000486 -> 0.000025`) and 10-step MSE by **22×** (`0.07462 -> 0.00333`).
8. **Depth-of-Locality Law in 2D Physics Transformers (Early Global Dials vs. Late Local Writers)**:
   - Confirmatory Experiment 1A (`run1_steering_verified_XL.json`, 21 frozen candidates across L0–L31) revealed a sharp spatial-localization transition with depth:
     - **L0–L24** (`L8 N1368`, `L9 N4765`, `L9 N1899`, `L17 N3336`, `L24 N1108`): $2\times 2$ patch steering broadcasts domain-wide (`loc = 6.8%–16.6%`) across downstream global attention blocks—matching global dials such as the **Layer-9 simulation-clock / $\Delta t$ pair (`L9 N4765`, `L9 N1899`)** where `L9 N4765` tracks analytical $\Delta t \in \{1,2,4,8\}$ with $\rho = +1.00$ and transfers zero-shot OOD at `OOD_z = +7.08`.
     - **L26–L27** (`L26 N3317`, `L27 N792`, `L26 N3787`, `L26 N886`): semi-local to local deep circuits (`loc = 49.5%–78.8%`, `4.0×–6.3×` enrichment) passing strict H6 criteria 4–5 layers before the output and transferring zero-shot at `OOD_z = -10.43` to `-13.48`.
     - **L31** (`L31 N213`, `L31 N445`): 100.0% spatially confined patch writers (`Direct Field Lens` 96% pure `vel_y` Gaussian stamp for `L31 N213`), transferring zero-shot OOD at up to **`OOD_z = +64.71`**.
9. **GPU-Accelerated Orthogonal QR & PCA (`eigh`) Eliminated Compute Bottlenecks**:
   - Moving Haar-random QR (`hooks.py`) and PCA covariance `eigh` (`sparsity.py`) to CUDA and hoisting orthogonal basis generation outside the `k_fractions` loop accelerated `d_mlp = 5120` 32-layer orthogonal controls by >400× (from ~56 min CPU down to ~8 seconds GPU) while preserving exact float32 orthogonality.


---

## Experiment 1B, Run 2, Run 3, Run 4, & Stage 4 Learnings (Unified Synthesis)

10. **Rollout-10 Top-20% Stabilization (`0.386×`) Is a Convective-Drift Variance Collapse**:
    - Auditing raw per-trajectory errors in `results/run1_sparsity_XL.json` (`n=6`: 4 `rayleigh_benard` + 2 `shear_flow`) revealed that intact 10-step NMSE (`0.2413 ± 0.2577`, 95% CI `[0.0715, 0.4244]`) was dominated by 3 high-drift turbulent Rayleigh–Bénard trajectories (`0.5371, 0.4970, 0.3814`). Ablating the bottom 80% weak GELU activations damps small-amplitude autoregressive error accumulation, collapsing mean NMSE to `0.0932` (`0.3864×`) and std `6×` (`0.0425`, CI `[0.0649, 0.1265]`)—whereas doing the exact same Top-20% truncation in a random orthogonal basis explodes error to `25.857×` (`6.2389`, $W=21, r=1.00$).
11. **Reconciling Goodfire (*Already Clean*) vs. Rosenfeld & Sonnewald (*Murky Physics*)**:
    - Experiment 1B, Run 2, and Run 3 resolved the apparent contradiction between Goodfire's LLM findings and Walrus's "Murky Physics" (`arXiv:2606.11657`): continuum fluid states live on strongly correlated low-rank POD manifolds, so **bulk linear readout** is distributed (PCA beats native at $K \le 10\%$, global mean $|r|$ is null `0.388 vs 0.407`, $L_1$ probes need `~64–95` neurons for `R² = 0.80–0.96`, and BatchTopK SAEs learn multi-neuron fluid modes with **0.0% near-copies**). Yet **causal actuation** is sharply sparse and native-privileged (`45×–78×` excess kurtosis, `2.5–2.8×` higher native selectivity than SAE atoms, `6.7×` cleaner gradient-screened native steering than best SAE atom, and zero-shot OOD velocity/vorticity/clock knobs).
12. **Cross-Scale Dual Trend (`S -> M -> L -> XL`)**:
    - While absolute Top-10% native sparsity improves strictly monotonically with scale (`3.365× -> 1.377×`, $\rho = +1.000$), random orthogonal $Q$ also benefits from wider hidden dimensions (`31.42× -> 3.99×`), narrowing the *relative* $Q$/Native gap from `9.34×` to `2.90×`—a crucial nuance that prevents overclaiming scale-driven basis privilege.
13. **Dense-GELU Physics Mechanics (Run 4)**:
    - GELU's bounded negative trough ($a \in [-0.17, 0)$) is nearly redundant (`1.1245×`), while its unbounded positive tail ($a > 0$) carries `>99%` of functional compute (`136.78×`).
    - Autoregressive `L31 N213` impulse steering (`t=1` only) reveals genuine learned Navier–Stokes momentum inertia: `95.8%` of injected vertical velocity persists across 9 untouched forward steps (`+0.01076 -> +0.01031`), cleanly separating instantaneous momentum injection from continuous body-force driving (`+0.08014`).
    - Lightweight 120-step Top-10% recovery fine-tuning on `GPhyT-S` slashes 10-step rollout error `36.5×` (`41.49× -> 1.138×`), proving that dense-GELU physics transformers can adapt rapidly to 90% hard sparsity.
14. **TeX Programmatic Macro Discipline & Zero Hand-Typed Numbers**:
    - Generating 240 pure-letter LaTeX macros (`generated_macros.tex`) and 7 booktabs tables (`tab_*.tex`) directly from raw `results/*.json` eliminated transcription drift across 21 pages. Key TeX hygiene lessons: (a) never include digits in LaTeX macro names (`\SAELSixFVU`, not `\SAEL6FVU`); (b) use `lmodern` + `\usepackage[expansion=false]{microtype}` on MiKTeX; (c) write `-{}-` for CLI flags inside `\texttt{}` to prevent en-dash ligatures.
