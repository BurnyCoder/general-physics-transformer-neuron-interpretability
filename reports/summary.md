# Executive Summary: Native Neuron Interpretability & Causal Steering in GPhyT-XL

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 5, 2026  
**Full Paper:** [`reports/paper.pdf`](paper.pdf) | **Interactive Atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) | **HF Collection:** [gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Core Thesis: Distributed Linear Readout vs. Sparse Causal Actuation

We tested Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) framework on the largest official **General Physics Transformer** ([Wiesner et al., 2025](https://arxiv.org/abs/2509.13805)) fitting local hardware—**GPhyT-XL** (795.81M parameters, 32 dense-GELU layers, 163,840 native neurons; 2.334 GB peak VRAM in `bfloat16`)—across 32 real Well trajectories (including 9 strictly isolated zero-shot OOD `turbulent_radiative_layer_2D` simulations), all four scales (`S, M, L, XL`), and 12 trained 4×-overcomplete BatchTopK SAEs.

Our experiments reconcile Goodfire's *"Already Clean"* findings with Rosenfeld & Sonnewald's *"Murky Physics"* critique ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)) via one unifying asymmetry: **bulk linear readout of continuum fluid fields is distributed across low-rank multi-neuron manifolds, whereas causal physical actuation is sharply sparse, heavy-tailed, and concentrated in individual native GELU neurons.**

---

## Key Verified Positive Results

1. **H6 Confirmed — Causally Steerable Native Physics Neurons**:
   - **20/21** frozen candidates exhibit exact monotonic dose-response (`|ρ| = 1.00`) across `α ∈ [-3σ, +3σ]`.
   - **4 strict local H6 passes** (beating `M=30` norm-matched random neurons, `M=30` norm-matched random directions, specificity `p95`, `≥60%` 2×2 patch locality, and necessity/patching): `L31 N213` (`vel_y`, `z = +15.61`, **zero-shot OOD `z = +64.71`**, `100.0%` locality), `L31 N445` (`vel_x`, `z = +14.80`, OOD `z = +30.14`, `100.0%` locality), deep `L26 N3317` (`vel_x`, `z = -14.27`, `78.5%` locality), and deep `L27 N792` (`vel_y`, `z = +13.74`, **OOD specificity `138.8`**).
   - **Deep Opposing Vorticity Pair**: `L26 N3787` (`z = +12.37`, OOD `z = +9.03`) and `L26 N886` (`z = -16.09`, OOD `z = -13.48`) compose linearly with **additivity `1.040`**.
   - **Twin Layer-9 Global Simulation-Clock (`Δt`) Dials**: `L9 N4765` (`z = +16.45`, OOD `z = +7.08`) and `L9 N1899` (`z = +15.30`, OOD `z = +6.55`) track analytical time-step strides `Δt ∈ {1,2,4,8}` monotonically (`ρ = +1.00 / -1.00`), broadcast globally (`9.6–10.1%`), and compose with **additivity `0.980`**.
   - **Physical Momentum Conservation & Clamping**: A single `t=1` impulse on `L31 N213` (`+0.01076`) is **95.8% conserved across 9 untouched autoregressive steps** (`+0.01031` at `t=10`); sustained steering acts as a continuous body force (`+0.08014`). Hard scalar clamping keeps `ρ = +1.00` on all 4 tested knobs (`|z| ∈ [4.30, 27.70]`).
2. **H1 & H3c Confirmed — Functional Sparsity, Rollout Stabilization, and Scale Law**:
   - Retaining **Top-20%** native GELU activations (80% ablated) yields **`1.002×`** intact 1-step NMSE and reduces 10-step rollout NMSE to **`0.386×`** (`67×` better than Orth-Q `25.86×`, collapsing rollout error std `6×` from `0.258` to `0.043`). **Top-10%** yields **`1.476×`** (passing `≤1.5×`) vs. Orth-Q `4.160×` (unanimous `9/9` trajectories, Holm `p_adj = 0.0137`).
   - Across `100×` parameters (`S -> M -> L -> XL`), Top-10% drops monotonically **`3.365× -> 2.290× -> 1.585× -> 1.377×`** (`ρ = +1.000`).
   - **GELU Positive Tail**: Removing the negative trough (`a < 0`) costs only **`1.1245×`**, whereas removing the positive tail (`a > 0`) explodes error to **`136.78×`**.
   - **R4.2 Top-10% Recovery Fine-Tune (`GPhyT-S`, 120 steps)**: Slashes Top-10% 10-step rollout error from **`41.49× -> 1.138×`** (**36.5× recovery**) and 1-step error from `3.577× -> 1.374×`.
3. **Heavy-Tailed Excess Kurtosis & Late-Layer Causal Recovery**:
   - Native neurons show **`45×–78×`** higher excess kurtosis across L0–L25 (`L0: 215.6 vs 4.7`), significant `L6` 2-observable rule detection AUROC (`0.781 vs 0.625`, `p = 0.00052`), and **`41.0%`** causal ablation-damage recovery in `L27` (exceeding `>30%`).

---

## Key Honest Negative & Falsified Results

1. **PCA Beats Native Sparsity at `K ≤ 10%` (H2a Nuance)**: PCA achieves `1.179×` (Top-5%) and `1.021×` (Top-10%) vs. native `3.505×` and `1.476×`, proving correlated low-rank POD fluid structure.
2. **Zero SAE Near-Copies Across All 12 BatchTopK SAEs (H4 Falsification)**: Despite lossless replacement (`0.996×–1.013×`, `val_fvu = 0.0642–0.1338`), **0.0%** of active SAE atoms match any single native neuron (`max |cos| > 0.80`; mean `0.059–0.068`). Meanwhile, native neurons keep **2.5×–2.8×** higher population physical selectivity (`0.406–0.452` vs. `0.145–0.180`), and gradient-screened `L27 N792` beats the best L27 SAE atom by **6.7×** in steering specificity (`29.7 vs 4.44`).
3. **Global Mean Linear Correlation & Reader Gini Are Null (H3a/b Falsification)**: Mean `max |r|` across 163,840 neurons is `0.3877` vs. `0.4065` random; downstream reader Gini (`0.621–0.668`) matches random directions (`p > 0.14`); Cayley rotational recovery is weak (`0.268–0.270` vs. null `0.240`, null in `L27`).
4. **Distributed Linear Readout (`arXiv:2606.11657`)**: $L_1$ Lasso probes achieve `R² = 0.80–0.96` in `L16` using `~64–95` neurons where single neurons fail (`vorticity`: `0.804 vs 0.077`).
5. **Depth-of-Locality Transition & OOD Sign Flips**: Early/mid layers (`L0–L25`) broadcast globally (`6.8–16.6%`, failing strict C4 `≥60%`), and compressible OOD physics can flip divergence actuator signs (`L24 N1574` fails ID `z = -0.72` despite OOD `z = +15.89`).
