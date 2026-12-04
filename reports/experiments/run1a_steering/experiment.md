# Experiment 1A (First Experiment): Discovering & Causally Validating Steerable Native Physics Neurons in `gphyt-XL`

**Date:** 2026-12-04  
**Status:** Completed (Confirmatory H6 Verified)  
**Main Model:** `gphyt-XL` (`bfloat16`, 795,813,125 params, 32 layers, 5,120 MLP neurons/layer = **163,840 native GELU neurons**)  
**Raw Results:** [`results/run1_steering_screen_XL.json`](../../../results/run1_steering_screen_XL.json), [`results/run1_steering_verified_XL.json`](../../../results/run1_steering_verified_XL.json), [`results/run1_synthetic_pde_probes_XL.json`](../../../results/run1_synthetic_pde_probes_XL.json)  
**Generated Table:** [`reports/tables/generated_tables.md`](../../tables/generated_tables.md)  
**Figures & Animated Rollouts:** `reports/figures/fig_steering_summary.png` & `reports/figures/steer_L*_N*_*.{png,gif}`

---

## 1. Objective & Preregistered Protocol (Zero Test Peeking)
Following the pre-specified protocol in [preregistration.md](../../preregistration.md) (Hypothesis **H6**), we test whether **individual native MLP neurons** inside pretrained `gphyt-XL` act as causally specific, bidirectional physical control knobs—without training any SAE or auxiliary probe:
1. **Discovery Split (In-Distribution `rayleigh_benard` + `shear_flow` only)**: Screen all **163,840 neurons across all 32 layers** via exact first-order gradient attribution $\mathbb{E}[\partial \Phi_m / \partial a_{L,n}] \cdot \sigma_{L,n}$ weighted by sign consistency and target-vs-collateral specificity across 11 physical observables.
2. **Validation Split (In-Distribution only)**: Freeze a non-overlapping shortlist of **21 distinct neurons** spanning Layers 0–31 (top overall + top deep-interior `L4..L27` per observable) **before touching Held-Out Test or Zero-Shot OOD data**.
3. **Held-Out Confirmatory Test + Zero-Shot OOD (`turbulent_radiative_layer_2D`) + Analytical PDE Probes**: Evaluate every frozen candidate on all 5 strict preregistered H6 criteria:
   - **C1 (Monotonicity)**: 7-point dose-response over $\alpha \in \{-3,-2,-1,0,+1,+2,+3\}\sigma$, requiring Spearman $|\rho| \ge 0.85, p < 0.01$.
   - **C2 (Norm-Matched Controls)**: At $\alpha = +2\sigma$, beats **$M=30$ exact residual-norm-matched random neurons** AND **$M=30$ exact residual-norm-matched random directions** in the same layer ($|z| > 1.5$, exact permutation $p < 0.05$, and Holm–Bonferroni corrected Student-$t$ $p_{t,\text{adj}} < 0.001$ across all 21 candidates).
   - **C3 (Specificity & Rollout Stability)**: Target-to-collateral shift ratio exceeds the **95th percentile** of the 60 norm-matched controls AND 10-step autoregressive rollouts remain finite and coherent.
   - **C4 (Spatial Locality)**: Localized $2\times 2$ patch steering concentrates $\ge 60\%$ of 1-step delta energy within the $4\times 4$ patch+halo (12.5% of domain area). We separately flag deep-circuit semi-local broadcast knobs (`PASS_BCAST`) passing C1, C2, C3, C5 with $\ge 2.0\times$ spatial enrichment.
   - **C5 (Necessity & Counterfactual Transfer)**: Beats random-neuron controls on either donor$\to$recipient counterfactual activation patching ($M=20$, $|z|>2.0, p_t < 0.01$) OR high-firing mean-ablation necessity ($M=15$, $|z|>2.0, p_t < 0.01$).

---

## 2. Headline Confirmatory Verdict: **H6 CONFIRMED**

Out of **21 frozen candidates** across 11 observables (with **20 / 21** showing exact $|\rho| = 1.00$ monotonic dose-response!):
- **4 native neurons pass ALL FIVE strict preregistered H6 criteria (`Y Y Y Y Y`, `PASS_LOCAL`)**—including **two deep interior circuit neurons (Layers 26 and 27)** 4–5 full transformer blocks before the output!
- **1 additional deep interior vorticity neuron (`L26 N3787`) passes C1, C2, C3, C5 with $4.0\times$ spatial enrichment (`PASS_BCAST`)**, forming an opposing vorticity pair with `L26 N886` (`loc = 78.8%`).
- **6 additional deep/early global circuit dials pass all four non-spatial criteria (`Y Y Y . Y`)**, revealing **twin Layer-9 global simulation-clock / $\Delta t$ dials (`L9 N4765`, `L9 N1899`)** whose perturbations broadcast uniformly across the entire 2D tank (`loc = 9.6%–10.1%`) through 22 downstream attention layers.

### Complete 21-Neuron Confirmatory Matrix (From `results/run1_steering_verified_XL.json`)

| Neuron | Observable | $\rho$ | $z_{\text{rand-N}}$ | $z_{\text{rand-dir}}$ | Spec / Ctrl p95 | $2\times 2$ Loc% | Patch $z$ | Ablate $z$ | **Zero-Shot OOD $z$** | C1–C5 | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L31 N213`** | `vel_y` | **+1.00** | **+15.61** | **+6.74** | 13.6 / 4.7 | **100.0%** (8.0×) | +35.4 | -19.3 | **+64.71** | `Y Y Y Y Y` | **PASS (Strict Local)** |
| **`L31 N445`** | `vel_x` | **+1.00** | **+14.80** | **+9.59** | 31.4 / 3.7 | **100.0%** (8.0×) | +35.9 | +13.6 | **+30.14** | `Y Y Y Y Y` | **PASS (Strict Local)** |
| **`L26 N3317`** | `vel_x` | **-1.00** | **-14.27** | **-13.54** | 12.1 / 7.2 | **78.5%** (6.3×) | -2.1 | +92.4 | **-10.43** | `Y Y Y Y Y` | **PASS (Strict Local)** |
| **`L27 N792`** | `vel_y` | **+1.00** | **+13.74** | **+12.22** | 29.7 / 15.9 | **75.3%** (6.0×) | -36.7 | -26.5 | **+10.81** | `Y Y Y Y Y` | **PASS (Strict Local)** |
| **`L26 N3787`** | `vorticity` | **+1.00** | **+12.37** | **+7.66** | 4.0 / 1.2 | **49.5%** (4.0×) | +10.0 | -81.8 | **+9.03** | `Y Y Y . Y` | **PASS (Deep Semi-Local)** |
| `L26 N886` | `vorticity` | -1.00 | -16.09 | -11.10 | 1.1 / 1.1 | 78.8% (6.3×) | +0.2 | +44.7 | -13.48 | `Y Y . Y Y` | Partial (tied C3 p95) |
| **`L9 N4765`** | `temporal_rate` | **+1.00** | **+16.45** | **+14.76** | 0.7 / 0.1 | 9.6% (0.8×) | +15.5 | -48.7 | **+7.08** | `Y Y Y . Y` | Global Clock Dial (L9) |
| **`L9 N1899`** | `temporal_rate` | **+1.00** | **+15.30** | **+11.60** | 0.9 / 0.1 | 10.1% (0.8×) | +5.9 | -46.2 | **+6.55** | `Y Y Y . Y` | Global Clock Dial (L9) |
| `L25 N1936` | `enstrophy` | -1.00 | -10.36 | -9.91 | 0.6 / 0.1 | 12.8% (1.0×) | -0.0 | -7.8 | +3.74 | `Y Y Y . Y` | Global Dial (OOD flip) |
| `L24 N1108` | `abs_divergence` | +1.00 | +8.47 | +8.35 | 0.3 / 0.1 | 16.6% (1.3×) | +21.3 | -16.0 | -7.43 | `Y Y Y . Y` | Global Dial (OOD flip) |
| `L24 N3110` | `high_freq_energy` | +1.00 | +8.45 | +7.08 | 0.7 / 0.2 | 10.9% (0.9×) | +2.4 | +10.7 | +1.56 | `Y Y Y . Y` | Global Spectral Dial |
| `L8 N1368` | `kinetic_energy` | -1.00 | -7.37 | -6.84 | 0.2 / 0.0 | 10.2% (0.8×) | -3.8 | -65.7 | -1.55 | `Y Y Y . Y` | Global KE Brake (L8) |
| `L24 N892` | `high_freq_energy` | -1.00 | -6.98 | -6.38 | 0.7 / 0.2 | 9.9% (0.8×) | +2.5 | +19.9 | +0.62 | `Y Y Y . Y` | Global Spectral Dial |
| `L1 N1497` | `shock_index` | -1.00 | -4.98 | -3.00 | 0.1 / 0.1 | 8.3% (0.7×) | -1.2 | +5.5 | +1.49 | `Y . Y . Y` | Partial (fails Holm C2) |
| `L1 N4140` | `enstrophy` | -1.00 | -4.40 | -4.89 | 0.3 / 0.2 | 8.8% (0.7×) | -0.4 | +3.1 | +0.45 | `Y Y Y . .` | Partial |
| `L23 N313` | `grad_pressure` | -1.00 | -4.19 | -4.33 | 0.0 / 0.0 | 11.5% (0.9×) | +1.4 | -0.2 | -2.89 | `Y . Y . .` | Partial |
| `L0 N3114` | `buoyancy_flux` | -1.00 | -4.04 | -3.90 | 1.3 / 0.7 | 6.8% (0.5×) | +0.5 | -3.8 | -0.51 | `Y . Y . Y` | Partial |
| `L20 N2274` | `shock_index` | +1.00 | +4.63 | +5.42 | 0.1 / 0.0 | 10.4% (0.8×) | +0.3 | -0.4 | -3.38 | `Y Y Y . .` | Partial |
| `L13 N2698` | `kinetic_energy` | -1.00 | -3.32 | -3.35 | 0.0 / 0.0 | 9.2% (0.7×) | +0.8 | -17.4 | +0.68 | `Y . Y . Y` | Partial |
| `L17 N3336` | `buoyancy_flux` | -1.00 | -2.85 | -3.01 | 2.4 / 0.7 | 10.3% (0.8×) | +0.4 | -2.0 | -4.11 | `Y . Y . .` | Partial |
| `L24 N1574` | `abs_divergence` | -0.75 | -0.72 | -0.83 | 0.0 / 0.1 | 16.6% (1.3×) | +14.1 | +11.1 | +15.89 | `. . . . Y` | **Negative (ID fail)** |

---

## 3. Depth Taxonomy & Controlled Analytical PDE Counterfactuals
1. **Empirical Proof of Goodfire's Depth Gradient (Early Global Dials $\to$ Late Local Writers)**:
   - Early/mid layers (`L0–L24`, e.g. `L0 N3114`, `L8 N1368`, `L9 N4765`, `L17 N3336`): localized $2\times 2$ patch steering diffuses to `6.8%–16.6%` (`0.5×–1.3×` uniform area), confirming that early neurons operate as **domain-wide broadcast dials** mediated by 8–31 downstream global self-attention blocks.
   - Deep interior layers (`L26–L27`: `L26 N3787`, `L26 N886`, `L26 N3317`, `L27 N792`): concentrate `49.5%–78.8%` (`4.0×–6.3×`) while still executing multi-layer physics circuits.
   - Output layer (`L31`: `L31 N213`, `L31 N445`): concentrate `100.0%` (`8.0×`), with Direct Field Lens showing 96% pure `vel_y` Gaussian patch stamps (`L31 N213`).
2. **Controlled Analytical PDE Verification (`run1_synthetic_pde_probes_XL.json`)**:
   - **`L9 N4765` (`temporal_rate`)**: Its natural firing tracks analytical time-step stride $\Delta t \in \{1, 2, 4, 8\}$ with **exact monotonic Spearman $\rho = +1.00$**!
   - **`L31 N213`, `L31 N445`, `L26 N3317`, `L27 N792`, `L26 N3787`, `L26 N886`**: Every single neuron shifts the exact predicted physical observable with **100% sign consistency across all 4 analytical PDE families** (Lamb–Oseen vortex, 2D planar Riemann shock, Kelvin–Helmholtz shear, buoyant thermal plume)!
3. **Honest Negative / Failure-Mode Findings**:
   - **Incompressible-to-compressible sign inversion**: `L24 N1574` (`abs_divergence`) fails in-distribution (`rho=-0.75, z=-0.72`) where $\nabla \cdot \mathbf{u} \approx 0$ (incompressible Rayleigh–Bénard & Shear Flow), yet jumps to `OOD_z = +15.89` on compressible `turbulent_radiative_layer_2D`; similarly `L24 N1108` (`abs_divergence`) and `L25 N1936` (`enstrophy`) flip sign between incompressible ID and compressible cooling OOD.
   - **Pressure-gradient & buoyancy-flux specificity**: `L23 N313` (`grad_pressure`) and `L17 N3336` (`buoyancy_flux`) achieve $\rho = -1.00$ but fall below Holm–Bonferroni $p_t < 0.001$ or C5 necessity.

## 4. Layman Summary
Inside a 796-million-parameter fluid-dynamics AI (`gphyt-XL`) containing 163,840 neurons, **nudging a single neuron** acts like turning a physical dial on the simulated fluid:
- **Velocity & Momentum Jets (`L31 N213`, `L31 N445`, `L26 N3317`, `L27 N792`)**: Turning a single neuron up or down cleanly accelerates or reverses horizontal ($u_x$) or vertical ($u_y$) fluid flow—even inside a tiny $2\times 2$ square patch of the tank—and transfers **zero-shot at up to 64.7 standard deviations** to completely unseen astrophysical cooling turbulence!
- **Swirl / Vorticity Knobs (`L26 N3787`, `L26 N886`)**: Five layers deep inside the network, one neuron adds clockwise swirl and another adds counter-clockwise swirl, transferring zero-shot (`+9.0σ` and `-13.5σ`) to unseen physics.
- **Simulation Clock Dial (`L9 N4765`, `L9 N1899`)**: Way down in Layer 9, twin neurons naturally track how big the simulation's time-step $\Delta t$ is (perfect $\rho = +1.00$ across $\Delta t \in \{1, 2, 4, 8\}$), and turning them up broadcasts across the entire tank to speed up how fast the fluid evolves!
