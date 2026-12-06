# Native Neuron Interpretability & Causal Steering in the General Physics Transformer (GPhyT)

> **Status: STUDY COMPLETE & INDEPENDENTLY AUDITED (All 6 Preregistered Phases Executed Across 4 PDE Regimes)**  
> 📄 [**Full NeurIPS/arXiv Paper (`reports/paper.pdf`)**](reports/paper.pdf) · 📋 [**Executive Summary**](reports/summary.md) · 📖 [**Complete Jargon Glossary — 56 Terms (Layman & Expert)**](docs/glossary.md) · 🔬 [**Independent Scientific Audit**](reports/reviews/independent-scientific-audit-2026-12-05.md) · 🌐 [**Interactive Neuron Atlas & Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) · 🤗 [**Hugging Face Collection (12 Trained SAEs + Full Atlas Dataset)**](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

Can we understand and directly steer a **Physics Foundation Model** by intervening on its **native MLP neurons**—without first training an auxiliary dictionary model?

This preregistered, independently audited study tests Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) framework on the largest official **General Physics Transformer** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805); [code](https://github.com/FloWsnr/General-Physics-Transformer); [checkpoints](https://huggingface.co/flwi/Physics-Foundation-Model)) fitting local hardware—**`GPhyT-XL` (795.81M parameters, 32 dense-GELU layers, 163,840 native neurons; 2.334 GB peak VRAM in `bfloat16`)**—alongside a **100× cross-scale sweep (`S -> M -> L -> XL`)**, **12 trained 4×-overcomplete JumpReLU BatchTopK Sparse Autoencoders**, **$L_1$ Lasso sparse probes**, and **controlled mechanistic ablations** across **42 real simulations spanning all four preregistered regimes** from *The Well* ([Ohana et al., 2024, arXiv:2412.00568](https://arxiv.org/abs/2412.00568)), with 100% strict zero-shot OOD isolation of all 9 astrophysical cooling trajectories (`turbulent_radiative_layer_2D`) across every experimental phase.

Our findings reconcile Goodfire's *"Already Clean"* thesis with Rosenfeld & Sonnewald's *"Sparse Probes and Murky Physics"* critique ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)) through a sharp empirical asymmetry:

> **Distributed Readout vs. Sparse Native Causal Actuation:** Passive linear and sparse-dictionary readout of continuum fluid fields is distributed across correlated, low-rank multi-neuron manifolds (PCA beats native sparsity on both 1-step and 10-step rollouts; global linear/rank selectivity, tail purity, Lie-exp rotational axis recovery, unbiased reader Gini, and unbiased rule AUROC/median recovery are all falsified; and JumpReLU BatchTopK SAEs have **0.0%** native near-copies while beating sparsity-matched native neurons on held-out selectivity by `+39%–+94%`). By contrast, **causal physical actuation** is sparse, heavy-tailed, and native-privileged: native Top-$K$ beats random orthogonal rotations on **18/18 trajectories** ($p_{\text{adj}} = 2.67\times 10^{-5}$), gradient-screened native neurons beat SAE atoms on **10/15** causal steering tests (`4/5` in `L27`, `2.58×` higher mean specificity), and individual native GELU neurons act as zero-shot transferable velocity, vorticity, and simulation-clock ($\Delta t$) control knobs obeying boundary-condition momentum physics.

---

## Whole-Paper Overview (X / Twitter Infographic)

![Whole-Paper Overview of GPhyT-XL Native Neuron Interpretability and Causal Steering](reports/figures/twitter_overview.png)

---

## Architecture & Experimental Methodology

![GPhyT-XL Native GELU Hook Architecture and 3-Pillar Interpretability Pipeline](reports/figures/fig0_architecture.png)

### How It Works — Plain-Language (Layman) vs. Expert Explanation

- **In Layman's Terms**: GPhyT is a 796-million-parameter physics AI trained on fluid and thermal simulation movies. Give it 4 snapshots of swirling plumes, shear flows, or shockwaves, and it predicts what happens next without ever being handed Newton's or Navier–Stokes equations. Most interpretability work assumes a network's raw neurons are an unreadable tangle and trains a separate "translator" (a Sparse Autoencoder) to decode them. Here, we tested **GPhyT's own built-in neurons** directly against every major statistical control. We discovered a crisp split: when passively *reading out* smooth fluid fields, teams of ~44–75 neurons or Sparse Autoencoder features outperform single built-in neurons—yet when actively *steering* the simulation, **individual built-in neurons act like physical control dials**, accelerating a local fluid jet, spinning up vortices 5 layers deep inside the network, or speeding up the simulation's internal clock even on completely unseen astrophysics simulations, while beating 100 out of 100 equally strong random perturbations.
- **In Expert Terms & Scientific Novelty**:
  1. **First Audited Native-Basis Benchmark on a Multi-Physics Foundation Model**: Tests Goodfire's five native-neuron pillars on a 796M dense-GELU PDE transformer across **42 real Well trajectories** (`rayleigh_benard`, `shear_flow`, `euler_multi_quadrants_openBC` with $\mathbf{u}=\mathbf{m}/\rho$ recovery, and 100\%-isolated zero-shot OOD `turbulent_radiative_layer_2D`), against **Complement**, **Random-$K$**, **3× Haar-random orthogonal $Q \in O(d_{\text{mlp}})$** ([Mezzadri, 2007](https://arxiv.org/abs/math-ph/0609050)), **Discovery PCA**, **Lie-exponential $SO(128)$ rotational optimization** (`n_null=1000`), **12 multi-seed JumpReLU BatchTopK SAEs** ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)), and **$L_1$ Lasso sparse linear probes** ([Gurnee et al., 2023](https://arxiv.org/abs/2305.01610); [Rosenfeld & Sonnewald, 2026](https://arxiv.org/abs/2606.11657)).
  2. **Dense GELU + Exact Direct Residual-Stream Linearized-LayerNorm Attribution**: Adapts linearized-norm attribution to GPhyT's `LayerNorm -> Linear -> GELU -> Linear` blocks via $P = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$, exact direct residual-stream write decomposition (`<1e-5` in `float32`), exact post-GELU random-direction chain-rule Jacobian $W_{\text{up}}^\top(\mathrm{GELU}'(z)\odot q)$, and unbiased `rand20` Mann–Whitney U testing.
  3. **Direct Field Lens & 25 Objective Fluid Observables**: Projects $W_{\text{down}}[:, n]$ directly through GPhyT's patchwise `LinearDetokenizer` into $16\times 16\times 5$ derivative stamps, evaluated against 25 normalized model-coordinate observables (including vorticity, enstrophy, divergence, $Q$-criterion [Hunt et al., 1988](https://ntrs.nasa.gov/citations/19890015184), shock index, buoyancy flux, temporal rate) and analytical PDE stimuli.
  4. **Strict Zero-Leakage Preregistration & Distribution-Free Controls**: All 6 hypotheses (`H1–H6`) were locked in [reports/preregistration.md](reports/preregistration.md) prior to Run 0. Steering candidates were frozen on ID Validation (21 neurons) and verified on Held-Out Test + OOD TRL against $M=30$–$100$ residual-norm-matched random neurons & directions with Shapiro–Wilk normality diagnostics, exact permutation $p$-values ([Phipson & Smyth, 2010](https://doi.org/10.2202/1544-6115.1585)), and Holm–Bonferroni correction ([Holm, 1979](https://www.jstor.org/stable/4615733)).

### Key Jargon at a Glance (Layman vs. Expert) — [Full 56-Term Glossary (`docs/glossary.md`)](docs/glossary.md)

Every term on the [Interactive GitHub Pages Lab](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/#glossary-panel) also has an instant hover/tap Layman & Expert tooltip. Here are the core terms used in the headline results below:

| Term | Layman (Plain English) | Expert Definition |
| :--- | :--- | :--- |
| **Native MLP Neuron (`GELU`)** | One built-in processing unit inside a layer of GPhyT (5,120 per layer × 32 layers = 163,840 total). | Scalar coordinate $n$ of post-GELU state $a=\mathrm{GELU}(W_{\text{up}}\,\mathrm{LN}(h)+b_{\text{up}})$. |
| **Steering Scalar $\alpha$ ($\sigma$ units)** | How far you turn a neuron's control dial up (`+`) or down (`-`) relative to its normal swing; `0` = untouched, `±2σ` = calibrated proof nudge, `±8σ` = strong visual demo. | Additive post-GELU intervention $a'_{L,n}=a_{L,n}+\alpha\sigma_{L,n}$ ($\sigma_{L,n}$ = Discovery std). |
| **Vorticity ($\omega$) / `vel_x, vel_y`** | `vel_x` = left/right wind speed (`←`/`→`); `vel_y` = up/down speed (`↓`/`↑`); **vorticity** = how fast a tiny pinwheel spins (`↺` red / `↻` blue). | Normalized channels $u_x$ (dim `-2`), $u_y$ (dim `-1`), and 2D curl $\omega=\partial_x u_y-\partial_y u_x$. |
| **`temporal_rate` ($\Delta t$)** | How fast the simulation's clock ticks between frames—like a video playback speed dial (fast-forward vs. slow-motion). | Pixelwise RMS increment $\|\mathbf{X}_t-\mathbf{X}_{t-1}\|_{\text{RMS}}$ across all 5 channels. |
| **Norm-Matched Random Control ($z_{\text{rn}}, p_{\text{perm}}$)** | Fair placebo test: push $M=100$ random neurons with the *exact same* electrical strength; $p_{\text{perm}}=0.0099$ means beating 100/100 controls without assuming a bell curve. | Null shifts matching $\|\delta_c W_{\text{down}}[:,c]\|_2$; exact Phipson–Smyth $p=(1+\#\{|c_i|\ge|t|\})/(M+1)$ gated by Shapiro–Wilk normality ($p_{\text{SW}}$). |
| **Patch Locality (`2×2` / `4×4` Halo)** | Nudge only the center `2×2` tile of the tank and measure what % of the fluid change stays inside the surrounding `4×4` neighborhood (and still stays there 2 frames later at Step 3). | Active-channel $\|\Delta y\|^2$ fraction inside the $4\times 4$ halo (`12.5%` area); `L31` 1-step `100%`† is architectural, while `L26` & step-3 prove genuine locality. |
| **Zero-Shot OOD (`TRL`)** | An unseen astrophysical cooling-cloud simulation kept 100% locked away during discovery to prove a control dial generalizes to totally new physics. | 9 `turbulent_radiative_layer_2D` trajectories strictly isolated from Discovery, Validation, PCA, and SAE training. |
| **Top-$K$ Sparsity, Orth-$Q$, & PCA** | Keep only the strongest $K\%$ of neurons (silencing 80–90%) and compare against keeping Top-$K$ after a random rotation ($Q$) or data-aligned compression (`PCA`). | Per-token Top-$K$ mean-ablation vs. Haar $Q\in O(d_{\text{mlp}})$ ([Mezzadri, 2007](https://arxiv.org/abs/math-ph/0609050)) and Discovery covariance eigenbasis (`PCA`), scored by NMSE ratio. |
| **JumpReLU BatchTopK SAE & Lasso Probe** | **SAE**: a separate 4×-wider translator network unpacking neurons into sparse dictionary atoms (`FVU` = info lost, `L0` = active count). **Lasso Probe**: a linear team of ~44–76 neurons reading out a field ($R^2$). | 20,480-latent BatchTopK (`k=32`) dictionary calibrated to JumpReLU ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)) and $L_1$ linear probes ([Rosenfeld & Sonnewald, 2026](https://arxiv.org/abs/2606.11657)). |

> *Need any other symbol or term (`NMSE`, `VRMSE`, `Spearman ρ`, `Holm p_adj`, `Shapiro p`, `Kurtosis`, `Leiden subcircuits`, `Counterfactual Patching`, `Boundary Conditions`, `Q-criterion`, etc.)?* See the auto-generated [**Complete 56-Term Layman & Expert Glossary (`docs/glossary.md`)**](docs/glossary.md).

---

## Highlights: What Works vs. What Doesn't (Audited Positive & Negative Results)

### Where Native Neurons Beat Baselines & Controls (Positive Results)
- **Strict Causal Single-Neuron Steering (`H6` Confirmed under $M=100$ Controls)**: **19/21** frozen candidates steer monotonically (`|\rho| = 1.00`), **3 pass all 5 strict local criteria** (`PASS_LOCAL`), and **2 deep vorticity units pass C1, C2, C3, C5 with $\ge 2.9\times$ enrichment** (`PASS_BCAST`):
  - **`L31 N213 -> vel_y` & `L31 N445 -> vel_x`**: $z_{\text{rn}} = +21.77 / +13.75$ ($M=100, p_{\text{perm}}=0.0099$, `3.09× / 3.06×` max control), zero-shot OOD $z = +5.61 / +14.58$, Direct Field Lens `96%` pure `vel_y` stamp on `L31 N213`; while 1-step `100.0%`† locality is architecturally trivial at `L31`, step-3 autoregressive propagation retains a non-trivial **`36.9%` / `15.4%`** inside the $4\times 4$ halo.
  - **Non-Trivial Deep Interior Strict-Local Pass (`L26 N3317 -> vel_x`)**: 5 transformer blocks before output, achieves $z_{\text{rn}} = -13.01, z_{\text{rd}} = -12.70$ ($M=100, p_{\text{perm}}=0.0099$), **non-trivial `60.0%` 1-step & `28.7%` step-3 locality**, signed ablation $z = +26.5$, and zero-shot OOD $z = -8.95$ (OOD specificity `9.02`).
  - **Deep Opposing Layer-26 Vorticity Pair (`L26 N886` & `L26 N3787 -> vorticity`)**: Gaussian random controls (Shapiro–Wilk $p = 0.39$–$0.48$), $z_{\text{rn}} = -14.62 / +9.96$ ($p_{\text{perm}}=0.0099$), 5-layer-deep locality `51.2% / 36.1%` (step-3 `30.5% / 22.3%`), zero-shot OOD $z = -5.11 / +11.97$, and **pair additivity `0.995`**.
  - **Twin Layer-9 Global Simulation-Clock ($\Delta t$) Dials (`L9 N4765` & `L9 N1899 -> temporal_rate`)**: Gaussian controls ($p_{\text{SW}} = 0.84$–$0.97$), pass C1, C2, C3, and BOTH C5 tests ($z_{\text{rn}} = +13.88 / +12.94$, OOD $z = +7.28 / +6.35$), broadcast domain-wide (`12.2–12.5%`), compose linearly (**additivity `0.945`**), and directionally track analytical $\Delta t \in \{1,2,4,8\}$ (`L9 N1899` swing `+1.089 -> -0.067`, $\rho = -1.00$ vs. `L9 N4765` $\rho = +1.00$; $n=4$ exact $p=0.0833$).
- **Boundary-Condition-Consistent Momentum Physics & Recovery FT (Run 4)**: On developed $t_0=195$ flows, a single $t=1$ impulse on `L31 N213` decays to **`58.2%`** against impermeable `rayleigh_benard` walls (as continuum mechanics requires) while persisting at **`117.0%`** in doubly-periodic `shear_flow` (vs. sustained body force `+0.0764`). GELU's positive tail carries predictive compute (`1.181×` removing negative trough vs. `90.77×` removing positive tail). Reproducible 120-step `GPhyT-S` Top-10% recovery FT (`--phase run4_ft`) cuts midpoint 10-step rollout error **`15.5×`** (`102.14× -> 6.57×`, dense trade-off `2.36×`).
- **Functional Sparsity, Random-Basis Privilege, & Scale Trend (`H1`, `H2a vs Q`, `H3c`)**: Across $N_{\text{test}}=18$ trajectories (4 domains), Native Top-10% = **`1.348×`** and Top-20% = **`0.970×`** 1-step pooled NMSE (midpoint 10-step **`1.606×`** vs. Orth-$Q$ `22.92×`, `14.3×` better), beating 3× Orth-$Q$ unanimously on **18/18 trajectories** ($p_{\text{adj}} = 2.67\times 10^{-5} \ll 0.01$) and inside every individual dataset. Across `S -> M -> L -> XL`, Top-10% drops monotonically **`3.439× -> 2.203× -> 1.690× -> 1.335×`** ($\rho = +1.000$).
- **Native Neurons Beat SAEs on Matched Gradient-Screened Causal Steering**: Across 5 observables × 3 depths under identical Discovery gradient screening and matched residual norms, native GELU neurons outperform JumpReLU BatchTopK SAE atoms in **`10 / 15`** comparisons and **`4 / 5`** in actuation layer `L27` (**`2.58×` higher mean specificity**: `3.86 vs 1.50`; `vel_y 7.93 vs 3.40`, `vel_x 6.96 vs 1.93`).

### Where Native Neurons Lose or Fail Hypotheses (Honest Negative & Falsified Results)
- **PCA Beats Native Sparsity on BOTH 1-Step & 10-Step Rollouts (`H2a` Split) & Per-Dataset Confounder**: Real Discovery PCA achieves **`0.995×`** (1-step Top-10%, $p=7.6\times 10^{-6}$) and **`1.225×`** (10-step Top-20%, $p=7.7\times 10^{-3}$; `1.444×` vs. `11.10×` at Top-10%). Pooled sparsity ratios are weighted by high-error OOD `TRL` (`1.06×`), while high-precision ID flows (`RB 20.0×`, `SF 523×`, `Euler 8.87×`) exhibit higher relative ratios at small absolute residuals.
- **0.0% SAE Near-Copies & SAE Readout Edge at Matched $L_0$ (`H4` Split)**: Across all 12 JumpReLU BatchTopK SAEs (`32,768` Discovery tokens, `1,200` steps, per-feature FVU `0.0765–0.1144`, `93.3–95.9%` dead latents on the low-rank manifold), **`0.0%`** of active atoms match any single native neuron (`mean max |cos| = 0.109–0.114`). Controlling for $L_0$ reverses the naive dense-vs-sparse selectivity comparison: **BatchTopK SAEs beat sparsity-matched native neurons (`L0=32`) at all 3 depths (`+39% / +94% / +46%`)**.
- **Lie-Exp Rotation (`H2b`), Census Selectivity/Purity (`H3a`), Unbiased Subcircuits (`H3b`), & Rule Recovery (`H5`) Are All Falsified**:
  - `H2b`: `0.0%` optimized $SO(128)$ axes align $>0.80$ (`cos=0.253–0.281` vs. `0.2402` null, `n_null=1000`); rotated kurtosis (`8.5–22.9`) vastly exceeds native (`2.9–4.0`).
  - `H3a`: Native loses to random directions on Pearson (`0.3974 vs 0.4190`), preregistered Spearman (`0.4264 vs 0.4356`), and $>p_{95}/>p_{99}$ tail purity ($p=0.997, 0.861$); only excess kurtosis is higher (`L0: 63.0 vs 2.1`).
  - `H3b & H5`: Eliminating `all40` selection bias (`unbiased rand20` + unpaired Mann–Whitney U + corrected post-GELU random Jacobian) makes Reader Gini ($p=0.093$–$0.350$) and Rule AUROC ($p=0.268$–$0.553$) completely null, and **median causal ablation-damage recovery is `0.000`** in all 3 layers.
- **Distributed Linear Readout (`arXiv:2606.11657`) & Non-Gaussian Velocity Nulls**: $L_1$ Lasso probes reach `R² = 0.79–0.83` (`vel_x, vel_y, vorticity`) in `L16` using `44–64` neurons where single neurons fail (`vorticity`: `0.787` vs. `0.150`). Late-layer velocity steering controls violate Gaussianity severely ($p_{\text{SW}} \sim 10^{-14}$), making exact non-parametric $M=100$ exceedance mandatory.

---

## Visual Input/Output Comparisons & Plain-English Steering Guide

> **Try It Interactively (No Physics Background Needed):** Open the [**Interactive Physics Neuron Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) to drag the **Steering Scalar ($\alpha$)** slider across **13 genuine `GPhyT-XL` forward passes** (`-12σ` to `+12σ`), switch between **Overlap (Contours + Δ Arrows)**, **Before/After Swipe Curtain**, **Ghost / Onion-Skin Overlay**, and **Δ Steered vs. Norm-Matched Random Control**, hover any pixel to read exact spot values, drag the 1D cross-section probe line, and switch scenes between Convection Plumes, Shear Billows, and **Zero-Shot OOD Astrophysics**. You can also launch the local live-GPU mode (`uv run python scripts/run_pipeline.py --phase steering_lab`) for arbitrary continuous $\alpha$ and click-anywhere localized $2\times 2$ patch steering on your own GPU.

### How to Read Steered Physics Neurons at a Glance (4 Flagship Control Dials)

![Visual Guide for Non-Physicists: How Single Native Neurons Steer GPhyT-XL](reports/figures/fig_steering_guide_layman.png)

Every detailed steering card below displays the simulation in its **natural 2:1 physical tank geometry** with a plain-English `"How to Read"` header and compares: **(1) Steered ($+8\sigma$ genuine `GPhyT-XL` demo) overlapped directly with Unsteered ($\alpha=0$) contours & $\Delta$ push arrows** (or $t-1 \to t$ plume trails for `temporal_rate`), **(2) Zoomed Spotlight with exact pixel readout**, **(3) Target $\Delta$ vs. (4) Norm-Matched Random Control $\Delta$ on the identical symmetric color scale**, **(5) Overlapped 1D Tank Slice**, **(6) Tank-Wide Mean Over Time (`t=1..10`) showing both audited $\pm 2\sigma$ and $\pm 8\sigma$**, **(7) Dose-Response Curve vs. $M=100$ Random Control p95 band**, and **(8) Localized $2\times 2$ Patch $\Delta$**:

| Up / Down Flow Dial (`L31 N213 -> vel_y`, `z=+21.8`, `s3=36.9%`) | Deep Left / Right Wind Dial (`L26 N3317 -> vel_x`, 5 layers deep, `z=-13.0`) |
| :---: | :---: |
| ![L31 N213 Steering Card](reports/figures/steer_L31_N213_vel_y.png) | ![L26 N3317 Steering Card](reports/figures/steer_L26_N3317_vel_x.png) |

| Deep Counter-Clockwise Swirl Dial (`L26 N3787 -> vorticity`, `OOD z=+12.0`) | Global Simulation Clock Dial (`L9 N4765 -> temporal_rate`, 23 layers deep, `z=+13.9`) |
| :---: | :---: |
| ![L26 N3787 Steering Card](reports/figures/steer_L26_N3787_vorticity.png) | ![L9 N4765 Steering Card](reports/figures/steer_L9_N4765_temporal_rate.png) |

| Interactive-Style Dial Sweep Animation (`L31 N213`: `-8σ ↔ 0 ↔ +8σ`) | Deep Interior Dial Sweep Animation (`L26 N3317`: `-8σ ↔ 0 ↔ +8σ`) |
| :---: | :---: |
| ![L31 N213 Dial Sweep](reports/figures/steer_L31_N213_vel_y.gif) | ![L26 N3317 Dial Sweep](reports/figures/steer_L26_N3317_vel_x.gif) |

### Quantitative Result Figures (All Auto-Generated Deterministically from Raw `results/`)

| Experiment 1A: Causal Steering Effect Sizes (`M=30–100`) | Experiment 1B: Sparsity & Privileged Basis ($N=18$, 4 Domains) |
| :---: | :---: |
| ![Steering Summary](reports/figures/fig_steering_summary.png) | ![Sparsity & Privileged Basis](reports/figures/fig1_sparsity_privileged_basis.png) |

| Experiment 1B: 32-Layer Pearson/Spearman Selectivity & Kurtosis | Experiment 1B: Unbiased Subcircuits, AUROC, & Median Recovery |
| :---: | :---: |
| ![Census & Kurtosis Depth](reports/figures/fig2_census_depth.png) | ![Subcircuits & Recovery](reports/figures/fig3_subcircuits_recovery.png) |

| Run 2: 100× Cross-Scale Cleanliness (`S -> M -> L -> XL`, $N=18$) | Run 3: 12 JumpReLU BatchTopK SAEs & Unclipped 12-Obs Lasso Probes |
| :---: | :---: |
| ![Cross-Scale Cleanliness](reports/figures/fig4_cross_scale.png) | ![BatchTopK SAEs & Probes](reports/figures/fig5_sae_and_probes.png) |

![Run 4 Controlled Ablations, Dual-BC Impulse Physics, and Reproducible Recovery Fine-Tuning](reports/figures/fig6_ablations_and_recovery.png)

---

## Side-by-Side Evaluation Tables (Single Source of Truth: `results/*.json`)

### 1. Headline Causal Single-Neuron Steering (`GPhyT-XL`, Exp 1A — Full 21-Neuron Table in [`generated_tables.md`](reports/tables/generated_tables.md))

| Neuron | Observable | $\rho$ | $z_{\text{rn}}$ ($M$) | $p_{\text{perm}}$ | Shapiro $p$ | $z_{\text{rd}}$ | $2\times 2$ Loc (Step-3) | Zero-Shot OOD $z$ | H6 Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L31 N213`** | `vel_y` | +1.00 | **+21.77** (100) | `0.0099` | `5.8e-14` | **+6.94** | **100.0%**† (36.9%) | **+5.61** | **PASS (Strict Local)** |
| **`L31 N445`** | `vel_x` | +1.00 | **+13.75** (100) | `0.0099` | `1.9e-12` | **+10.03** | **100.0%**† (15.4%) | **+14.58** | **PASS (Strict Local)** |
| **`L26 N3317`** | `vel_x` | -1.00 | **-13.01** (100) | `0.0099` | `1.6e-06` | **-12.70** | **60.0%** (28.7%) | **-8.95** | **PASS (Strict Local)** |
| **`L26 N886`** | `vorticity` | -1.00 | **-14.62** (100) | `0.0099` | `0.39` | **-13.58** | **51.2%** (30.5%) | **-5.11** | **PASS (Deep Broadcast)** |
| **`L26 N3787`** | `vorticity` | +1.00 | **+9.96** (100) | `0.0099` | `0.48` | **+8.17** | **36.1%** (22.3%) | **+11.97** | **PASS (Deep Broadcast)** |
| **`L9 N4765`** | `temporal_rate` | +1.00 | **+13.88** (100) | `0.0099` | `0.84` | **+11.44** | 12.2% (10.5%) | **+7.28** | Global Clock Dial (C1/2/3/5) |
| **`L9 N1899`** | `temporal_rate` | +1.00 | **+12.94** (100) | `0.0099` | `0.97` | **+11.67** | 12.5% (12.4%) | **+6.35** | Global Clock Dial (C1/2/3/5) |
| `L27 N792` | `vel_y` | +1.00 | +10.79 (100) | `0.0099` | `1.7e-12` | +12.64 | 57.3% (33.3%) | **+21.86** | Partial (fails C4/C5) |
| `L24 N1574` | `abs_divergence` | -0.21 | +3.66 (30) | `0.0323` | `0.91` | +3.87 | 29.2% (12.9%) | +7.79 | Negative (fails ID C1/C2) |

*† `L31` 1-step `100.0%` locality is architecturally guaranteed by GPhyT's patchwise `LinearDetokenizer`; non-trivial step-3 retention and 5-layer-deep `L26` confinement prove genuine spatial locality.*

### 2. Functional Sparsity & Privileged Basis (`GPhyT-XL`, $N_{\text{test}}=18$ Trajs, Total-Field NMSE / Intact)

| Regime | Native Top-$K$ | Random Orth $Q$ | Real PCA Basis | Random-$K$ | Complement | Holm $p_{\text{adj}}$ ($Q$ vs Native) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Step Top-5%** (95% ablated) | **2.767×** | 6.145× | *1.153×* | 74.602× | 2.62× | `2.67e-05` |
| **1-Step Top-10%** (90% ablated) | **1.348×** | 3.546× | *0.995×* | 31.970× | 4.70× | `2.67e-05` |
| **1-Step Top-20%** (80% ablated) | **0.970×** | 2.089× | *0.960×* | 10.083× | 23.03× | `2.67e-05` |
| **10-Step Midpoint Top-10%** ($N=18$) | **11.102×** | 49.995× | *1.444×* | 126,132× | 1,181× | `p_raw = 3.81e-06` |
| **10-Step Midpoint Top-20%** ($N=18$) | **1.606×** | 22.924× | *1.225×* | 13,233× | 45,850× | `p_raw = 3.81e-06` |

### 3. Cross-Scale (`S -> XL`), JumpReLU BatchTopK SAEs (3 Seeds), & Controlled Ablations

| Benchmark / Ablation | Native / Treatment | Baseline / Control | Key Audited Result |
| :--- | :---: | :---: | :--- |
| **Cross-Scale Top-10% (`S -> M -> L -> XL`, $N=18$)** | `3.439× -> 2.203× -> 1.690× -> 1.335×` | Orth-$Q$: `25.13× -> 3.42×` | Monotonic $\rho = +1.000$; $Q$/Nat narrows `7.31× -> 2.56×`; Spearman loses to random at every scale |
| **JumpReLU SAEs (`L6 / L16 / L27`, 3 seeds, 32k tok)** | Matched-$L_0$ Nat: `0.155 / 0.129 / 0.187` | SAE (`L0≈38`): **`0.215 / 0.249 / 0.272`** | **0.0% near-copies** (`FVU 0.077–0.114`, `93–96%` dead); **SAEs beat matched-$L_0$ native readout `+39–+94%`** |
| **Gradient-Screened Steering H2H (`L6, L16, L27`)** | **Native wins `10 / 15`** (`L27`: `3.86`) | SAE (`L27` mean spec): `1.50` | **Native neurons beat SAE atoms `4/5` in `L27` (`2.58×` higher specificity)** |
| **$L_1$ Lasso Sparse Probes (`L16`, all 12 obs)** | Multi-neuron (~44–76 units): mean `R² = 0.499` (`vel_x 0.829`, `vel_y 0.812`, `vort 0.787`) | Single neuron mean `0.146` (`vort 0.150`) | Confirms distributed linear readout ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)) |
| **GELU Sign Split (`GPhyT-XL`, $N=18$)** | Remove negative trough ($a < 0$): **`1.1811×`** | Remove positive tail ($a > 0$): `90.77×` | Positive tail carries functional compute |
| **Dual-BC Impulse Rollout (`L31 N213`, $t_0=195$)** | Wall-BC `RB`: **`58.2%`** retention | Periodic-BC `SF`: **`117.0%`** retention | Matches continuum boundary-condition momentum physics |
| **R4.2 Top-10% Recovery FT (`GPhyT-S`, `--phase run4_ft`)** | Post-FT 10-step rollout: **`6.574×`** | Pre-FT 10-step rollout: `102.14×` | **`15.5×` rollout recovery** (`1-step 22.39× -> 4.13×`; dense trade-off `2.36×`) |

---

## Data Flow When You Run the Project

```mermaid
flowchart LR
    A["Well HDF5 Splits + Analytical PDEs<br/>(42 trajs: RB, SF, Euler u=m/rho, 100% OOD TRL)"] --> B["GPhyT Checkpoints<br/>(XL bf16 Main + S/M/L)"]
    B --> C["src/gphyt_interp/hooks.py<br/>(Post-GELU 512x5120 Hook Engine)"]
    C --> D["scripts/run_pipeline.py<br/>(run0, run1_steer, run1_clean, run2, run3, run4, run4_ft)"]
    D --> E["results/*.json & *.npz<br/>(Single Source of Truth)"]
    D --> F["FastAPI Live Dashboard<br/>(http://127.0.0.1:8765)"]
    E --> G["scripts/generate_artifacts.py<br/>(One-Command Deterministic Build)"]
    G --> H["reports/paper.pdf + figures/ + tables/<br/>& site/ Interactive Neuron Atlas"]
```

1. **Data & Model Loading (`data_loader.py`, `model_loader.py`)**: Streams trajectory-disjoint Discovery/Validation/Test windows (`4×256×128×5`) with `zscore` normalization, canonical axis alignment, Euler $\mathbf{u}=\mathbf{m}/\rho$ recovery, and 100% OOD TRL isolation into `GPhyT` (`bfloat16`).
2. **Hook & Attribution Engine (`hooks.py`, `observables.py`, `steering.py`)**: Intercepts post-GELU MLP activations across all 32 blocks for Top-$K$/weak-band/Orth-$Q$/PCA interventions, Direct Field Lens projection, gradient screening, and localized/global steering against $M=30$–$100$ controls with Shapiro–Wilk normality diagnostics.
3. **Training, Probing, & Ablations (`sae_baseline.py`, `subcircuits.py`, `eval_descriptions.py`, `experiments.py`)**: Trains multi-seed JumpReLU BatchTopK SAEs, fits 12-observable $L_1$ Lasso probes, runs unbiased direct-residual linearized-LN subcircuits/Leiden modes, and executes reproducible R4.2 recovery fine-tuning while streaming live metrics to `dashboard.py`.
4. **One-Command Artifact Regeneration (`scripts/generate_artifacts.py`)**: Reads raw `results/*.json` & `.npz` (zero hand-typed numbers) to rebuild every PNG, animated rollout GIF, Markdown/LaTeX table, inline LaTeX macro (`generated_macros.tex`), and interactive web bundle (`site/data/atlas_summary.json`).

---

## Installation, Setup, & Full Reproduction

### Prerequisites
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/), CUDA-capable GPU (tested on NVIDIA GeForce RTX 5070 Laptop 8 GB VRAM, PyTorch 2.11 + CUDA 12.8; total logged GPU runtime across all audited phases `~5.2 hours`), optional MiKTeX/TeX Live (`pdflatex`) to recompile `reports/paper.pdf`.

### Quickstart

```powershell
# 1. Clone repository
git clone https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability.git
cd general-physics-transformer-neuron-interpretability

# 2. Configure local storage paths (recommended if C: space is tight)
Copy-Item .env.example .env
# Edit .env to set GPHYT_DATA_DIR, GPHYT_CKPT_DIR, HF_HOME

# 3. Install pinned dependencies into local .venv
uv sync

# 4. Run unit & integration test suite (17 tests) + lint check
uv run pytest -q
uv run ruff check --select F src scripts tests

# 5. Regenerate ALL figures, GIFs, Markdown/LaTeX tables, macros, & web atlas from raw results/
uv run python scripts/generate_artifacts.py

# 6. (Optional) Launch the interactive local live-GPU Physics Neuron Steering Lab (http://127.0.0.1:8765)
uv run python scripts/run_pipeline.py --phase steering_lab --variant XL

# 7. (Optional) Re-run individual experimental phases on GPU (live metrics dashboard via --phase dashboard)
uv run python scripts/run_pipeline.py --phase run0
uv run python scripts/run_pipeline.py --phase run1_steer --variant XL
uv run python scripts/run_pipeline.py --phase steering_sweeps --variant XL
uv run python scripts/run_pipeline.py --phase run1_clean --variant XL
uv run python scripts/run_pipeline.py --phase run2
uv run python scripts/run_pipeline.py --phase run3 --variant XL
uv run python scripts/run_pipeline.py --phase run4 --variant XL
uv run python scripts/run_pipeline.py --phase run4_ft --variant S

# 8. (Optional) Recompile LaTeX paper from deterministic macros & tables
Push-Location reports; pdflatex -interaction=nonstopmode paper.tex; pdflatex -interaction=nonstopmode paper.tex; Pop-Location
```

---

## Repository Structure & Features

- **`src/gphyt_interp/`**: Modular library (`config.py`, `data_loader.py`, `model_loader.py`, `hooks.py`, `observables.py`, `sparsity.py`, `census.py`, `subcircuits.py`, `eval_descriptions.py`, `steering.py`, `sae_baseline.py`, `experiments.py`, `pipeline.py`, `stats.py`, `dashboard.py`, `logging_utils.py`).
- **`scripts/`**: Single CLI orchestrator (`run_pipeline.py`), deterministic artifact/macro/table/GIF builder (`generate_artifacts.py`), and checkpoint/Well downloader (`fast_download.py`).
- **`third_party/General-Physics-Transformer/`**: Vendored official GPhyT architecture ([MIT License](https://github.com/FloWsnr/General-Physics-Transformer)).
- **`reports/`**: Full manuscript ([`paper.pdf`](reports/paper.pdf), [`paper.tex`](reports/paper.tex)), [`summary.md`](reports/summary.md), [`literature-review.md`](reports/literature-review.md), [`state-of-the-art-review.md`](reports/state-of-the-art-review.md), locked [`preregistration.md`](reports/preregistration.md), [`planned-runs.md`](reports/planned-runs.md), experiment reports (`reports/experiments/`), independent scientific audit ([`independent-scientific-audit-2026-12-05.md`](reports/reviews/independent-scientific-audit-2026-12-05.md)), auto-generated figures (`reports/figures/`) & tables (`reports/tables/`).
- **`docs/`**: Technical architecture docs ([`docs/architecture.md`](docs/architecture.md)) and complete 56-term Layman & Expert jargon glossary ([`docs/glossary.md`](docs/glossary.md)).
- **`site/`**: Deployed interactive static GitHub Pages Neuron Atlas & Steering Lab.
- **`results/`**: Raw JSON & NPZ outputs (single source of truth).
- **Technologies**: Python 3.12 (`uv`), PyTorch 2.11 (CUDA 12.8, `bfloat16`), `einops`, `h5py`, `scipy`, `scikit-learn`, `igraph` + `leidenalg`, `matplotlib`, `imageio`, `FastAPI` + `uvicorn`, `huggingface-hub`, LaTeX (`pdflatex`).

---

## Completed Milestones & Next-Steps Roadmap

- [x] **Stages 0–2**: Repo scaffolding, literature & SoTA reviews, locked preregistration (`H1–H6`), modular `src/gphyt_interp/` engine, live dashboard.
- [x] **Run 0**: Locked `GPhyT-XL` (`bfloat16`, `2.334 GB` peak VRAM) + 4-domain intact baseline across **42 real Well trajectories** (including `euler_multi_quadrants_openBC` with $\mathbf{u}=\mathbf{m}/\rho$).
- [x] **Experiment 1A (`H6` Confirmed)**: Screened all 163,840 neurons, validated 21 frozen candidates (`M=30–100` controls, Shapiro–Wilk normality, `3` strict local passes incl. deep `L26 N3317`, `2` deep vorticity passes, twin Layer-9 $\Delta t$ clock dials, zero-shot OOD transfer).
- [x] **Experiment 1B**: $N_{\text{test}}=18$ 1-step & developed-midpoint 10-step sparsity with real PCA (`p_adj = 2.67e-5`), `n_null=1000` Lie-exp $SO(128)$ rotation, 163k-neuron Pearson/Spearman/purity census, unbiased `rand20` MWU subcircuits & rule recovery.
- [x] **Run 2 (`H3c` Confirmed on Sparsity)**: 100× cross-scale sweep (`S -> M -> L -> XL`, $N=18$, monotonic $\rho = +1.000$).
- [x] **Run 3 (`H4` Audited + HF Upload)**: 12 multi-seed JumpReLU BatchTopK SAEs (`32,768` tokens, `1,200` steps, `0` TRL leakage, `0.0%` near-copies, sparsity-matched selectivity & gradient-screened H2H steering) + 12-observable $L_1$ Lasso probes.
- [x] **Run 4**: Zero vs. mean ablation, GELU sign split, matched Add-vs-Clamp, pair circuits, dual wall-BC vs. periodic-BC developed-frame impulse tests, and reproducible `GPhyT-S` R4.2 Top-10% recovery fine-tuning (`--phase run4_ft`).
- [x] **Independent Scientific Audit & Remediation**: Fixed 21 methodological/statistical/physics/citation defects, expanded tests to `17/17`, regenerated all figures/tables/macros/site/PDF, and archived everything to GitHub and Hugging Face.
- [ ] **Future Work 1**: Extend single-neuron causal steering screens directly to supersonic compressible shockwave domains (`euler_multi_quadrants_openBC`) and 3D turbulence models.
- [ ] **Future Work 2**: Scale Top-10% sparsity-recovery fine-tuning (R4.2) directly to `GPhyT-XL` via LoRA/QLoRA with mixed dense+sparse regularization to eliminate the `2.36×` dense trade-off.
- [ ] **Future Work 3**: Trace multi-hop attention + MLP circuits connecting Layer-9 $\Delta t$ clock dials to Layer-26 vorticity/velocity actuators.

---

## Key References & Prior Work Built Upon

- Wiesner, F., Gray, Z. J., Wessling, M., & Baek, S. (2025). *Towards a Physics Foundation Model* (GPhyT). [arXiv:2509.13805](https://arxiv.org/abs/2509.13805) · [GitHub](https://github.com/FloWsnr/General-Physics-Transformer) · [Hugging Face](https://huggingface.co/flwi/Physics-Foundation-Model)
- Cammarata, N. (2026). *Neural Networks Are Already Clean*. Goodfire. [already-clean.goodfire.com](https://already-clean.goodfire.com/)
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an Interpretable Basis*. Goodfire. [goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
- Ohana, R., et al. (2024). *The Well: A Large-Scale Collection of Diverse Physics Simulations for Machine Learning*. [arXiv:2412.00568](https://arxiv.org/abs/2412.00568)
- Rosenfeld, K., & Sonnewald, M. (2026). *Sparse Probes and Murky Physics: A Case Study of Interpretability Challenges in a Foundation Model for Continuum Dynamics*. [arXiv:2606.11657](https://arxiv.org/abs/2606.11657)
- Tolooshams, B., Shen, A., & Anandkumar, A. (2025). *Mechanistic Interpretability with Sparse Autoencoder Neural Operators*. [arXiv:2509.03738](https://arxiv.org/abs/2509.03738)
- Patil, N. N., Eshwar, R. A., & Honnavar, G. V. (2026). *PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders*. [arXiv:2609.07061](https://arxiv.org/abs/2609.07061)
- Qi, Z., & Earls, C. (2026). *Mechanistic Interpretability and Causal Feature Steering of Neural Quantum States via Sparse Autoencoders*. [arXiv:2607.01336](https://arxiv.org/abs/2607.01336)
- Bussmann, B., Leask, P., & Nanda, N. (2024). *BatchTopK Sparse Autoencoders*. [arXiv:2412.06410](https://arxiv.org/abs/2412.06410)
- Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., & Bertsimas, D. (2023). *Finding Neurons in a Haystack: Case Studies with Sparse Probing*. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610)
- Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
- Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. [Transformer Circuits](https://transformer-circuits.pub/2023/monosemantic-features)
- Elhage, N., et al. (2022). *Toy Models of Superposition*. [Transformer Circuits](https://transformer-circuits.pub/2022/toy_model/index.html)
- Mezzadri, F. (2007). *How to Generate Random Matrices from the Classical Compact Groups*. [arXiv:math-ph/0609050](https://arxiv.org/abs/math-ph/0609050)
- Phipson, B., & Smyth, G. K. (2010). *Permutation P-values Should Never Be Zero*. [DOI:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585)
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. [Scandinavian Journal of Statistics](https://www.jstor.org/stable/4615733)
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: Guaranteeing Well-Connected Communities*. [arXiv:1810.08473](https://arxiv.org/abs/1810.08473)
- Hunt, J. C. R., Wray, A. A., & Moin, P. (1988). *Eddies, Streams, and Convergence Zones in Turbulent Flows*. [NASA CTR-S88](https://ntrs.nasa.gov/citations/19890015184)
- Lones, M. A. (2021). *How to Avoid Machine Learning Pitfalls*. [arXiv:2108.02497](https://arxiv.org/abs/2108.02497)
- Lipton, Z. C., & Steinhardt, J. (2018). *Troubling Trends in Machine Learning Scholarship*. [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)
