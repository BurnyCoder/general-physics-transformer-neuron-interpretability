# Executive Summary: Native Neuron Interpretability & Causal Steering in GPhyT-XL

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 5, 2026 (Post Independent Scientific Audit)  
**Full Paper:** [`reports/paper.pdf`](paper.pdf) | **Independent Audit:** [`independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md) | **Interactive Atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) | **HF Collection:** [gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Core Thesis: Distributed Readout vs. Sparse Native Causal Actuation

We tested Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) framework on **GPhyT-XL** ([Wiesner et al., 2025](https://arxiv.org/abs/2509.13805); 795.81M parameters, 32 dense-GELU layers, 163,840 native neurons; 2.334 GB peak VRAM in `bfloat16`) across **42 real Well trajectories spanning all 4 preregistered PDE regimes** (`rayleigh_benard`, `shear_flow`, `euler_multi_quadrants_openBC` with $\mathbf{u}=\mathbf{m}/\rho$, and 100%-isolated zero-shot OOD `turbulent_radiative_layer_2D`), all four scales (`S, M, L, XL`), and 12 newly trained $4\times$-overcomplete JumpReLU BatchTopK SAEs.

Our audited findings reconcile *"Already Clean"* with Rosenfeld & Sonnewald's *"Murky Physics"* critique ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)): **passive linear and sparse-dictionary readout is distributed across correlated low-rank fluid modes (where PCA, JumpReLU SAEs at matched $L_0$, and Lasso probes outperform single native neurons), whereas causal physical actuation is sparse, heavy-tailed, and native-privileged.**

---

## Key Audited Positive Results

1. **H6 Confirmed Under $M=100$ Non-Parametric Controls**:
   - **19/21** frozen Validation candidates achieve exact monotonic dose-response (`|\rho| = 1.00`).
   - **3 strict local H6 passes (`PASS_LOCAL`)**: output actuators `L31 N213` (`vel_y`, $z_{\text{rn}}=+21.77$, $p_{\text{perm}}=0.0099$, step-3 persistence `36.9%`, OOD $z=+5.61$) and `L31 N445` (`vel_x`, $z_{\text{rn}}=+13.75$, OOD $z=+14.58$), PLUS **5-layer-deep non-trivial `L26 N3317`** (`vel_x`, $z_{\text{rn}}=-13.01$, non-trivial `60.0%` 1-step & `28.7%` step-3 locality, signed ablation $z=+26.5$, OOD $z=-8.95$).
   - **2 deep opposing Layer-26 vorticity passes (`PASS_BCAST`)**: `L26 N886` ($z_{\text{rn}}=-14.62$, `51.2%` loc, OOD $z=-5.11$) and `L26 N3787` ($z_{\text{rn}}=+9.96$, `36.1%` loc, OOD $z=+11.97$) against Gaussian controls ($p_{\text{SW}}=0.39$–$0.48$), composing linearly (**additivity `0.995`**).
   - **Twin Layer-9 global simulation-clock ($\Delta t$) dials**: `L9 N4765` ($z_{\text{rn}}=+13.88$, OOD $z=+7.28$) and `L9 N1899` ($z_{\text{rn}}=+12.94$, OOD $z=+6.35$) against Gaussian controls ($p_{\text{SW}}=0.84$–$0.97$), passing C1, C2, C3, and BOTH C5 tests with **additivity `0.945`** and directional analytical $\Delta t$ tracking (`L9 N1899`: `+1.089 -> -0.067`).
   - **Boundary-Condition Momentum Physics & R4.2 FT (Run 4)**: On developed `t0=195` frames, a single `t=1` impulse on `L31 N213` decays to **`58.2%`** against impermeable `rayleigh_benard` walls while persisting at **`117.0%`** in doubly-periodic `shear_flow` (vs. sustained `+0.0764`). Reproducible 120-step `GPhyT-S` recovery FT (`--phase run4_ft`) cuts 10-step Top-10% rollout error **`15.5×`** (`102.14× -> 6.57×`; dense trade-off `2.36×`).
2. **H1, H2a (vs. $Q$), & H3c Confirmed ($N_{\text{test}}=18$, $p_{\text{adj}} = 2.67\times 10^{-5}$)**:
   - Pooled Top-20% native = **`0.970×`** 1-step and **`1.606×`** midpoint 10-step rollout (`14.3×` better than Orth-$Q$ `22.92×`); Top-10% = **`1.348×`** vs. Orth-$Q$ `3.546×`, beating Orth-$Q$ unanimously on **18/18 trajectories** and inside every individual dataset.
   - Across `S -> M -> L -> XL`, Top-10% drops monotonically **`3.439× -> 2.203× -> 1.690× -> 1.335×`** ($\rho=+1.000$), while $Q$/Native narrows `7.31× -> 2.56×`.
   - GELU's positive tail drives compute (`1.181×` removing negative trough vs. `90.77×` removing positive tail).
3. **Native Neurons Win Matched Gradient-Screened Causal Steering Against SAEs**:
   - Under identical Discovery gradient screening and matched residual perturbation norms, native GELU neurons beat JumpReLU BatchTopK SAE atoms in **`10 / 15`** layer-observable pairs and **`4 / 5`** targets in `L27` (**`2.58×` higher mean specificity**: `3.86 vs 1.50`).

---

## Key Audited Negative & Falsified Results

1. **PCA Beats Native Sparsity on BOTH 1-Step & 10-Step Rollouts (`H2a` Split)**: Real Discovery PCA achieves `0.995×` (1-step Top-10%, $p=7.6\times 10^{-6}$) and **`1.225×`** (10-step Top-20%, $p=7.7\times 10^{-3}$; `1.444×` vs. `11.10×` at Top-10%). Pooled sparsity ratios are heavily weighted by OOD `TRL` (`1.06×`), whereas high-precision ID flows (`RB 20.0×`, `SF 523×`, `Euler 8.87×`) exhibit larger relative ratios.
2. **0.0% SAE Near-Copies & SAE Readout Edge at Matched $L_0$ (`H4` Split)**: Across all 12 JumpReLU BatchTopK SAEs (`32,768` tokens, `1,200` steps, per-feature FVU `0.0765–0.1144`, `93.3–95.9%` dead latents), **`0.0%`** of active atoms match any single native neuron (`mean max |cos| = 0.109–0.114`). Controlling for $L_0$ reverses naive selectivity: **SAEs beat sparsity-matched native neurons (`L0=32`) at all 3 depths (`+39% / +94% / +46%`)**.
3. **H2b, H3a, H3b, & H5 All Falsified**: Lie-exp $SO(128)$ rotation finds `0.0%` axes $>0.80$ (`rot kurtosis 8.5–22.9` vs. native `2.9–4.0`); native neurons lose to random directions on Pearson (`0.397 vs 0.419`), preregistered Spearman (`0.426 vs 0.436`), and tail purity ($p\ge 0.86$); eliminating `all40` selection bias (`unbiased rand20` + MWU) yields null Reader Gini ($p=0.093$–$0.350$), null Rule AUROC ($p=0.268$–$0.553$), and **`0.000` median causal recovery** across all 3 layers.
4. **Distributed Linear Readout & Non-Gaussian Velocity Control Nulls**: $L_1$ Lasso probes reach `R² = 0.79–0.83` (`vel_x, vel_y, vorticity`) in `L16` using `44–64` units (all 12 observables reported unclipped), and late-layer velocity random-neuron controls fail Shapiro–Wilk normality at $p_{\text{SW}} \sim 10^{-14}$.
