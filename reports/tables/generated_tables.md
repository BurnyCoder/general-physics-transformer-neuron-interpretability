# Auto-Generated Quantitative Tables (From Raw `results/`)

## Verdict Scoreboard: Literal Preregistration vs. As Published (audit 2026-12-06)

| Hypothesis | Preregistered rule | Literal verdict (audit) | As published 2026-12-05 | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| H1 functional sparsity | Top-20% 1-step NMSE ≤ 2.0× intact and native beats Random-20% | Falsified in-distribution (median 68.4×, 6/6 ID trajs > 2×); holds only on OOD TRL (median 0.87×); aggregation-dependent overall | Confirmed (pooled 0.970×; TRL = 97.5% of denominator) | Causal ablation (mean-ablation) |
| H2a privileged basis | Native < 3 Haar Q and < PCA at K ∈ {5,10,20}% | Supported vs Q and Random-K; not vs PCA (native better on 7/18 trajs at K=20%) | Supported vs Q; PCA discussed | Causal ablation |
| H2b rotation recovery | Optimized rotation recovers native basis better than random orthogonal, p < 0.001 | Supported as written (cos 0.252–0.281 vs null 0.240, p = 9.99e-04); deviations: SO(128) not SO(5120), weak null | Falsified (post-hoc '0% axes > 0.8' rule) | Optimization vs random null |
| H3c cross-scale | Spearman(log params, cleanliness) > 0 | Weakly supported: ρ = +1 (n = 4, exact one-sided p = 0.0417) for Top-10% tolerance and for mean peak Spearman selectivity (ρ = +1); random directions show the same selectivity trend (ρ = +1, post hoc); not monotone within RB/SF | Confirmed (no p-value) | Correlation across 4 models |
| H4 SAE vs native | SAEs win if <10% aligned AND ablations hurt more AND higher steering specificity (p_adj < 0.01) | Not met. Gradient-selected: native wins 10/15 (sign p = 0.15); correlation-selected: 7/15 (SAE higher mean); SAEs badly undertrained; H4(ii) not run | Natives win (gradient-selected only) | Steering + ablation |
| H5 rules/recovery | Median AUROC > 0.70 and median recovery > 0.15, above random rules (p_adj < 0.01) | Not met. Median AUROC > 0.70 on all 40 units (L6/L16/L27: 0.72/0.82/0.90), but these include top-correlated units; on the unbiased rand20 subset 0.67/0.70/0.80 vs random 0.64/0.70/0.75 (MWU p = 0.27–0.55); recovery not interpretable (ablation damage ≈ noise; zero-filled median 0) | Partially falsified (median recovery 0.000) | Prediction + ablation |
| H6 single-neuron steering | All of C1–C5 incl. C2 Holm p_adj < 0.001 & Cohen's d > 1.5, C4 > 60%, C5 p_adj < 0.01 | 0/21 pass (C2 unattainable with M = 30–100); fresh-data replication: confirmed only with the trivial-locality caveat, for layer-31 units only (2/7 literal) | Confirmed (3 pass + 2 'broadcast', amended post hoc) | Steering vs random controls |

## Verified Steerable Native Neurons (GPhyT-XL, 6 ID / 9 OOD Test Trajectories)

| Layer | Neuron | Target Observable | Dose-Resp ρ | Shift (+2σ) | z vs Rand Neurons (M) | p_perm (raw) | Shapiro p | z vs Rand Dirs | Patch Loc (Step-3 / Enr.) | OOD z (TRL) | H6 Verdict |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L31 | N213 | `vel_y` | +1.00 | +0.01071 | +21.77 (M=100) | 0.0099 | 5.8e-14 | +6.94 | 100.0%* (37% / 8.0x) | +5.61 | Amended post-hoc pass (literal: fail) |
| L31 | N445 | `vel_x` | +1.00 | +0.002666 | +13.75 (M=100) | 0.0099 | 1.9e-12 | +10.03 | 100.0%* (15% / 8.0x) | +14.58 | Amended post-hoc pass (literal: fail) |
| L26 | N3317 | `vel_x` | -1.00 | -0.001926 | -13.01 (M=100) | 0.0099 | 1.6e-06 | -12.70 | 60.0% (29% / 4.8x) | -8.95 | Amended post-hoc pass (literal: fail) |
| L26 | N886 | `vorticity` | -1.00 | -7.668e-05 | -14.62 (M=100) | 0.0099 | 3.9e-01 | -13.58 | 51.2% (31% / 4.1x) | -5.11 | Post-hoc 'broadcast' (not an H6 pass) |
| L26 | N3787 | `vorticity` | +1.00 | +4.694e-05 | +9.96 (M=100) | 0.0099 | 4.8e-01 | +8.17 | 36.1% (22% / 2.9x) | +11.97 | Post-hoc 'broadcast' (not an H6 pass) |
| L9 | N4765 | `temporal_rate` | +1.00 | +0.0004802 | +13.88 (M=100) | 0.0099 | 8.4e-01 | +11.44 | 12.2% (11% / 1.0x) | +7.28 | Partial (amended) |
| L9 | N1899 | `temporal_rate` | +1.00 | +0.0006114 | +12.94 (M=100) | 0.0099 | 9.7e-01 | +11.67 | 12.5% (12% / 1.0x) | +6.35 | Partial (amended) |
| L27 | N792 | `vel_y` | +1.00 | +0.002098 | +10.79 (M=100) | 0.0099 | 1.7e-12 | +12.64 | 57.3% (33% / 4.6x) | +21.86 | Partial (amended) |
| L25 | N1936 | `enstrophy` | -1.00 | -2.81e-05 | -10.41 (M=30) | 0.0323 | 9.5e-01 | -10.20 | 14.1% (13% / 1.1x) | -2.35 | Partial (amended) |
| L0 | N3114 | `buoyancy_flux` | -1.00 | -0.0004626 | -10.09 (M=30) | 0.0323 | 9.2e-01 | -6.98 | 12.8% (13% / 1.0x) | -0.87 | Partial (amended) |
| L24 | N3110 | `high_freq_energy` | +1.00 | +7.531e-05 | +8.60 (M=30) | 0.0323 | 3.1e-01 | +7.27 | 13.6% (12% / 1.1x) | +2.55 | Partial (amended) |
| L8 | N1368 | `kinetic_energy` | -1.00 | -0.001125 | -6.30 (M=30) | 0.0323 | 3.7e-01 | -5.87 | 15.7% (13% / 1.3x) | -1.72 | Partial (amended) |
| L24 | N892 | `high_freq_energy` | -1.00 | -9.033e-05 | -6.24 (M=30) | 0.0323 | 7.1e-03 | -6.14 | 15.6% (12% / 1.2x) | -0.88 | Partial (amended) |
| L24 | N1108 | `abs_divergence` | +0.75 | +0.0001617 | +5.37 (M=30) | 0.0323 | 3.7e-01 | +6.47 | 29.4% (17% / 2.4x) | -1.80 | Partial (amended) |
| L17 | N3336 | `buoyancy_flux` | -1.00 | -0.0001381 | -4.65 (M=30) | 0.0323 | 2.7e-01 | -4.32 | 13.2% (12% / 1.1x) | -1.97 | Partial (amended) |
| L1 | N4140 | `enstrophy` | -1.00 | -7.362e-05 | -4.44 (M=30) | 0.0323 | 2.9e-01 | -5.21 | 14.2% (18% / 1.1x) | +0.38 | Partial (amended) |
| L24 | N1574 | `abs_divergence` | -0.21 | +8e-05 | +3.66 (M=30) | 0.0323 | 9.1e-01 | +3.87 | 29.2% (13% / 2.3x) | +7.79 | Partial (amended) |
| L20 | N2274 | `shock_index` | +1.00 | +2.027e-06 | +3.51 (M=30) | 0.0323 | 4.5e-01 | +3.69 | 19.5% (12% / 1.6x) | -0.67 | Partial (amended) |
| L23 | N313 | `grad_pressure` | -1.00 | -1.403e-05 | -3.49 (M=30) | 0.0323 | 4.9e-02 | -4.19 | 17.9% (13% / 1.4x) | -2.00 | Partial (amended) |
| L1 | N1497 | `shock_index` | -1.00 | -3.696e-06 | -3.36 (M=30) | 0.0323 | 9.0e-02 | -2.34 | 15.3% (15% / 1.2x) | +1.02 | Partial (amended) |
| L13 | N2698 | `kinetic_energy` | -1.00 | -0.000239 | -2.46 (M=30) | 0.0968 | 4.9e-01 | -2.60 | 14.1% (11% / 1.1x) | -2.48 | Partial (amended) |

## Functional Sparsity & Privileged Basis (GPhyT-XL, $N=18$ Held-Out Trajectories, Total-Field Energy NMSE Ratio)

| Retained K (%) | Ablated (%) | Native 1-st | Orth-Q 1-st | PCA 1-st | Random-K 1-st | Complement 1-st | p_adj (Orth vs Nat) | Native 10-st | Orth-Q 10-st | PCA 10-st |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1% | 99.0% | **12.993x** | 41.634x | 3.118x | 156.617x | 1.23x | 2.67e-05 | — | — | — |
| 2% | 98.0% | **6.998x** | 17.294x | 1.813x | 130.552x | 1.53x | 2.67e-05 | — | — | — |
| 5% | 95.0% | **2.767x** | 6.145x | 1.153x | 74.602x | 2.62x | 2.67e-05 | 36.475x | 946.86x | 1.913x |
| 8% | 92.0% | **1.669x** | 4.189x | 1.020x | 44.101x | 3.74x | 2.67e-05 | — | — | — |
| 10% | 90.0% | **1.348x** | 3.546x | 0.995x | 31.970x | 4.70x | 2.67e-05 | 11.102x | 49.99x | 1.444x |
| 20% | 80.0% | **0.970x** | 2.089x | 0.960x | 10.083x | 23.03x | 2.67e-05 | 1.606x | 22.92x | 1.225x |
| 50% | 50.0% | **0.990x** | 1.123x | 0.983x | 3.138x | 155.37x | 2.67e-05 | 1.142x | 1.76x | 1.027x |

## Cross-Scale Cleanliness Sweep (GPhyT-S -> M -> L -> XL)

| Variant | Params (M) | MLP Neurons | Intact NMSE | Native Top-10% | Orth-Q Top-10% | Q/Native Gap | Native Top-20% | Orth-Q Top-20% | Median Kurtosis | Mean Native \|r\| |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S** | 7.99 | 9,216 | 0.05679 | **3.439x** | 25.125x | 7.31x | **1.616x** | 11.190x | 3.92 | 0.3891 |
| **M** | 111.60 | 36,864 | 0.05678 | **2.203x** | 12.407x | 5.63x | **1.291x** | 5.063x | 2.67 | 0.3919 |
| **L** | 384.89 | 98,304 | 0.05916 | **1.690x** | 4.615x | 2.73x | **1.150x** | 2.552x | 3.47 | 0.3876 |
| **XL** | 795.81 | 163,840 | 0.06498 | **1.335x** | 3.418x | 2.56x | **0.965x** | 2.040x | 3.52 | 0.3815 |

## BatchTopK SAEs (3 Seeds, 4x Overcomplete, One Global Inference Threshold; Badly Undertrained) & Sparse Linear Probes (GPhyT-XL)

| Layer | Val FVU (total-var.) | Dead Latents (%) | Active Atoms | Mean Max \|cos\| | Near-Copy (>0.8) | Full SAE | Dense Nat Sel. | Density-Matched Nat Sel. (legacy, all-latent density) | SAE Sel. | Probe Mean R² |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L6** | 0.1144 ± 0.0006 | 93.3% | 1460 | 0.1090 | **0.0%** | 1.027x | 0.3802 | 0.1548 | 0.2149 | 0.521 |
| **L16** | 0.0868 ± 0.0007 | 95.4% | 900 | 0.1138 | **0.0%** | 1.042x | 0.3889 | 0.1287 | 0.2494 | 0.499 |
| **L27** | 0.0765 ± 0.0005 | 95.9% | 611 | 0.1127 | **0.0%** | 1.096x | 0.4241 | 0.1870 | 0.2724 | 0.324 |

## Controlled Ablations (GPhyT-XL)

- **GELU Sign Split**: Removing negative trough ($a<0$) = **1.1811×** intact; removing positive tail ($a>0$) = **90.77×** intact.
- **Zero vs. Mean @ Top-10%**: Mean-Ablation = **1.335×** (Orth-Q 3.410×) vs. Zero-Ablation = **2.401×** (Orth-Q 8.992×).
- **Pair Steering (`L9 temporal_rate`)**: `N4765 + (+1)*N1899` additivity = **0.945**.
- **Pair Steering (`L26 vorticity`)**: `N886 + (-1)*N3787` additivity = **0.995**.
- **R4.2 Top-10% Recovery FT (`gphyt-S`, 120 steps)**: 1-step `22.389× -> 4.134×`; 10-step rollout **`102.14× -> 6.574×`**.

## Confirmatory H6 Replication on Fresh Trajectories (addendum §2)

| Unit | Target | S (18 trajs) | p_perm neurons (exc/N) | p_perm dirs | Holm p Wilcoxon (neur) | Glass Δ | C1 | C2 | C3 | C4 loc | C5 | Literal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| L31 N213 | `vel_y` | +0.01071 | 0.004 (10/2750) | 1.33e-04 | 2.67e-05 | 7.4 | ✓ | ✓ | ✓ | 1.000 | ✓ | PASS |
| L31 N445 | `vel_x` | +0.002665 | 0.002 (9/5119) | 1.33e-04 | 2.67e-05 | 9.6 | ✓ | ✓ | ✓ | 1.000 | ✓ | PASS |
| L26 N3317 | `vel_x` | -0.00293 | 1.95e-04 (0/5119) | 1.33e-04 | 2.67e-05 | 13.4 | ✓ | ✓ | ✓ | 0.559 | ✓ | fail |
| L26 N886 | `vorticity` | -0.0001045 | 3.91e-04 (1/5119) | 1.33e-04 | 2.67e-05 | 16.0 | ✓ | ✓ | ✓ | 0.442 | ✗ | fail |
| L26 N3787 | `vorticity` | +6.86e-05 | 0.001 (6/5119) | 1.33e-04 | 2.67e-05 | 11.6 | ✓ | ✓ | ✓ | 0.353 | ✗ | fail |
| L9 N4765 | `temporal_rate` | +0.0009908 | 3.91e-04 (1/5119) | 1.33e-04 | 1.07e-04 | 22.2 | ✓ | ✓ | ✓ | 0.119 | ✓ | fail |
| L9 N1899 | `temporal_rate` | +0.001268 | 1.95e-04 (0/5119) | 1.33e-04 | 1.07e-04 | 22.6 | ✓ | ✓ | ✓ | 0.122 | ✓ | fail |

Family verdict: **confirmed only with the trivial-locality caveat, for layer-31 units only** (2/7 units replicate under the literal rules, 0 under the strict rules).

