# Auto-Generated Quantitative Tables (From Raw `results/`)

## Verified Steerable Native Neurons (GPhyT-XL)

| Layer | Neuron | Target Observable | Dose-Resp ρ | Shift (+2σ) | z vs M=30 Rand Neurons | p_t (Holm) | z vs M=30 Rand Dirs | Patch Locality (Enrich.) | OOD z (TRL) | H6 Verdict |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L31 | N213 | `vel_y` | +1.00 | +0.01075 | +15.61 | 3.49e-14 | +6.74 | 100.0% (8.0x) | +64.71 | **PASS (Strict Local)** |
| L31 | N445 | `vel_x` | +1.00 | +0.002661 | +14.80 | 1.23e-13 | +9.59 | 100.0% (8.0x) | +30.14 | **PASS (Strict Local)** |
| L26 | N3317 | `vel_x` | -1.00 | -0.002937 | -14.27 | 2.92e-13 | -13.54 | 78.5% (6.3x) | -10.43 | **PASS (Strict Local)** |
| L27 | N792 | `vel_y` | +1.00 | +0.003024 | +13.74 | 7.14e-13 | +12.22 | 75.3% (6.0x) | +10.81 | **PASS (Strict Local)** |
| L26 | N3787 | `vorticity` | +1.00 | +7.206e-05 | +12.37 | 9.07e-12 | +7.66 | 49.5% (4.0x) | +9.03 | **PASS (Deep Broadcast)** |
| L9 | N4765 | `temporal_rate` | +1.00 | +0.001025 | +16.45 | 9.86e-15 | +14.76 | 9.6% (0.8x) | +7.08 | Partial |
| L26 | N886 | `vorticity` | -1.00 | -0.000106 | -16.09 | 1.67e-14 | -11.10 | 78.8% (6.3x) | -13.48 | Partial |
| L9 | N1899 | `temporal_rate` | +1.00 | +0.001283 | +15.30 | 5.55e-14 | +11.60 | 10.1% (0.8x) | +6.55 | Partial |
| L25 | N1936 | `enstrophy` | -1.00 | -9.887e-05 | -10.36 | 5.61e-10 | -9.91 | 12.8% (1.0x) | +3.74 | Partial |
| L24 | N1108 | `abs_divergence` | +1.00 | +0.0003724 | +8.47 | 4.16e-08 | +8.35 | 16.6% (1.3x) | -7.43 | Partial |
| L24 | N3110 | `high_freq_energy` | +1.00 | +0.000268 | +8.45 | 4.16e-08 | +7.08 | 10.9% (0.9x) | +1.56 | Partial |
| L8 | N1368 | `kinetic_energy` | -1.00 | -0.002497 | -7.37 | 5.59e-07 | -6.84 | 10.2% (0.8x) | -1.55 | Partial |
| L24 | N892 | `high_freq_energy` | -1.00 | -0.0003716 | -6.98 | 1.37e-06 | -6.38 | 9.9% (0.8x) | +0.62 | Partial |
| L1 | N1497 | `shock_index` | -1.00 | -1.05e-05 | -4.98 | 2.70e-04 | -3.00 | 8.3% (0.7x) | +1.49 | Partial |
| L20 | N2274 | `shock_index` | +1.00 | +4.968e-06 | +4.63 | 6.18e-04 | +5.42 | 10.4% (0.8x) | -3.38 | Partial |
| L1 | N4140 | `enstrophy` | -1.00 | -0.0002076 | -4.40 | 9.66e-04 | -4.89 | 8.8% (0.7x) | +0.45 | Partial |
| L23 | N313 | `grad_pressure` | -1.00 | -4.458e-05 | -4.19 | 1.45e-03 | -4.33 | 11.5% (0.9x) | -2.89 | Partial |
| L0 | N3114 | `buoyancy_flux` | -1.00 | -0.0005313 | -4.04 | 1.73e-03 | -3.90 | 6.8% (0.5x) | -0.51 | Partial |
| L13 | N2698 | `kinetic_energy` | -1.00 | -0.0006719 | -3.32 | 8.49e-03 | -3.35 | 9.2% (0.7x) | +0.68 | Partial |
| L17 | N3336 | `buoyancy_flux` | -1.00 | -0.0002223 | -2.85 | 1.77e-02 | -3.01 | 10.3% (0.8x) | -4.11 | Partial |
| L24 | N1574 | `abs_divergence` | -0.75 | -8.429e-06 | -0.72 | 4.82e-01 | -0.83 | 16.6% (1.3x) | +15.89 | Partial |

## Functional Sparsity & Privileged Basis (GPhyT-XL, Held-Out 1-Step NMSE Ratio)

| Retained K (%) | Ablated (%) | Native Top-K | Random Orth Q | PCA Basis | Random-K | Complement | p_adj (Orth vs Native) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1% | 99.0% | **19.938x** | 42.907x | 3.441x | 169.553x | 1.33x | 0.01367 |
| 2% | 98.0% | **10.811x** | 18.820x | 1.962x | 138.089x | 1.65x | 0.01367 |
| 5% | 95.0% | **3.505x** | 7.788x | 1.179x | 76.901x | 3.11x | 0.01367 |
| 8% | 92.0% | **1.885x** | 5.114x | 1.045x | 45.264x | 4.92x | 0.01367 |
| 10% | 90.0% | **1.476x** | 4.160x | 1.021x | 32.425x | 6.44x | 0.01367 |
| 20% | 80.0% | **1.002x** | 2.278x | 0.996x | 12.095x | 21.37x | 0.01367 |
| 50% | 50.0% | **1.007x** | 1.138x | 1.001x | 3.419x | 133.70x | 0.01367 |

## Cross-Scale Cleanliness Sweep (GPhyT-S -> M -> L -> XL)

| Variant | Params (M) | MLP Neurons | Intact NMSE | Native Top-10% | Orth-Q Top-10% | Q/Native Gap | Native Top-20% | Orth-Q Top-20% | Median Kurtosis | Mean Native \|r\| |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S** | 7.99 | 9,216 | 0.04148 | **3.365x** | 31.416x | 9.34x | **1.608x** | 11.398x | 8.60 | 0.3945 |
| **M** | 111.60 | 36,864 | 0.04071 | **2.290x** | 15.167x | 6.62x | **1.220x** | 5.755x | 10.76 | 0.3850 |
| **L** | 384.89 | 98,304 | 0.04266 | **1.585x** | 5.343x | 3.37x | **1.067x** | 2.782x | 10.61 | 0.3840 |
| **XL** | 795.81 | 163,840 | 0.04582 | **1.377x** | 3.991x | 2.90x | **0.973x** | 2.187x | 8.90 | 0.3950 |

## BatchTopK SAEs (3 Seeds, 4x Overcomplete) & Sparse Linear Probes (GPhyT-XL)

| Layer | Val FVU (3-seed) | Active Atoms / 20,480 | Mean Max \|cos\| | Near-Copy (>0.8) | Full SAE NMSE | Keep-Unique | Native Selectivity | SAE Selectivity | Sparse Probe Mean R² |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L6** | 0.1338 ± 0.0011 | 2733 | 0.0681 | **0.0%** | 1.001x | 1.001x | **0.4059** | 0.1452 | 0.519 |
| **L16** | 0.0994 ± 0.0002 | 2765 | 0.0668 | **0.0%** | 0.996x | 0.996x | **0.4101** | 0.1506 | 0.587 |
| **L27** | 0.0642 ± 0.0027 | 1228 | 0.0587 | **0.0%** | 1.013x | 1.013x | **0.4518** | 0.1802 | 0.326 |

## Controlled Ablations (GPhyT-XL)

- **GELU Sign Split**: Removing negative trough ($a<0$) = **1.1245×** intact; removing positive tail ($a>0$) = **136.78×** intact.
- **Zero vs. Mean @ Top-10%**: Mean-Ablation = **1.377×** (Orth-Q 4.067×) vs. Zero-Ablation = **3.018×** (Orth-Q 12.845×).
- **Pair Steering (`L9 temporal_rate`)**: `N4765 + (+1)*N1899` additivity = **0.980**.
- **Pair Steering (`L26 vorticity`)**: `N3787 + (-1)*N886` additivity = **1.040**.
- **R4.2 Top-10% Recovery FT (`gphyt-S`, 120 steps)**: 1-step `3.577× -> 1.374×`; 10-step rollout **`41.49× -> 1.138×`**.

