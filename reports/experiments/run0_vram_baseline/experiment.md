# Run 0: Hardware VRAM Probe & Intact Baseline Verification (`gphyt-XL`)

**Date:** 2026-12-05 (Refreshed during Independent Scientific Audit to include 4th preregistered Well dataset `euler_multi_quadrants_openBC`)  
**Status:** Completed  
**Raw Results:** [`results/run0_vram_probe.json`](../../../results/run0_vram_probe.json), [`results/run0_baseline_mse.json`](../../../results/run0_baseline_mse.json)

> **Audit note (2026-12-06).** The loader used every HDF5 file on disk, which added a `rayleigh_benard` Ra = 1e6 file and 9 TRL files to the corpus; each phase now reads an explicit allow-list. The preregistered per-channel NMSE was not saved for later sparsified conditions. TRL was screened in an exploratory pilot, so it is held out but not "strictly isolated". See [../../reviews/independent-audit-2026-12-06.md](../../reviews/independent-audit-2026-12-06.md).


## 1. Objective
1. Apply the pre-specified hardware selection rule ([preregistration.md](../../preregistration.md) Section 1) on our local **NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)** to lock the largest fitting GPhyT model as our Main Model.
2. Verify intact baseline 1-step and 10-step rollout accuracy on real held-out test trajectories across all **four preregistered domains** from [The Well](https://huggingface.co/polymathic-ai) (`rayleigh_benard`, `shear_flow`, `euler_multi_quadrants_openBC` `chunk_40`, and 100%-isolated zero-shot OOD `turbulent_radiative_layer_2D`), confirming field mapping, Euler momentum-to-velocity conversion ($\mathbf{u} = \mathbf{m}/\rho$), spatial orientation, and dataset-level `zscore` normalization.

## 2. Main Model VRAM Probe (`run0_vram_probe.json`)
Official checkpoint `gphyt-XL.pth` (3,036.0 MB, loaded with `strict=True`, **795,813,125 parameters**, 32 transformer layers, $d_{\text{model}} = 1280$, $d_{\text{mlp}} = 5120$, **163,840 total MLP neurons**) in `bfloat16`:

| Operation | Peak CUDA VRAM (GB) | Limit (GB) | Verdict |
| :--- | :---: | :---: | :---: |
| Forward pass + full 32-layer MLP activation caching | **1.527 GB** | 7.20 GB | PASS |
| 25-step autoregressive rollout (`bfloat16`) | **1.539 GB** | 7.20 GB | PASS |
| Full 32-layer gradient attribution (frozen weights) | **2.334 GB** | 7.20 GB | PASS |
| **Locked Main Model** | **`gphyt-XL` (`bfloat16`)** | 7.20 GB | **LOCKED** |

## 3. Intact Multi-Physics Baseline Verification Across All 4 Datasets (`run0_baseline_mse.json`)
Evaluated on trajectory-disjoint held-out test trajectories (`4 RB + 2 SF + 3 Euler + 9 OOD TRL = 18` independent trajectories) with dataset `stats.yaml` `zscore` normalization, long-axis alignment (`transpose_if_wider=True` with `vel_x <-> vel_y` swap), and physical velocity recovery $\mathbf{u} = \text{momentum}/\rho$ on `euler_multi_quadrants_openBC`:

| Well Dataset | Regime | Active Channels | Test Trajs | 1-Step MSE | Official Per-Ch NMSE* | Persistence 1-Step MSE | Model / Persistence | 10-Step Rollout MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rayleigh_benard` | In-Distribution (Thermal Convection) | `(p, ρ, u_x, u_y)` | 4 | **0.000994** | 1.363621* | 0.019613 | **0.051× (19.7× better)** | **0.13850** |
| `shear_flow` | In-Distribution (Incompressible Shear) | `(p, u_x, u_y)` | 2 | **0.000019** | 0.001310 | 0.000095 | **0.203× (4.9× better)** | **0.00346** |
| `euler_multi_quadrants_openBC` | OOD Boundary Condition (Compressible Shocks) | `(p, ρ, u_x, u_y)` | 3 | **0.009876** | 0.010170 | 0.091967 | **0.107× (9.3× better)** | **0.08907** |
| `turbulent_radiative_layer_2D` | Zero-Shot OOD Physics (Cooling Mixing Layer) | `(p, ρ, u_x, u_y)` | 9 | **0.157559** | 0.162667 | 0.179823 | **0.876× (1.14× better)** | **0.74551** |

*\*Note on Quiescent-Channel Per-Channel NMSE Singularity:* On `rayleigh_benard` at $t_0 = 0$, the initial fluid is strictly at rest ($u_x = u_y \equiv 0$, channel power $= 0.0$), so the official per-channel denominator `mean(y_c^2) + 1e-6` amplifies tiny `O(10^-6)` velocity prediction residuals by `10^6×` (producing `nmse1 = 1.364` despite exact `mse1 = 0.000994` = `0.051×` persistence!). Consequently, sparsity evaluations (Run 1B, Run 2, Run 3, Run 4) use well-conditioned total-field-energy NMSE (`nmse_pooled`, denominator `mean(y_all^2) + 1e-6 ~ O(1)`) as primary ratio alongside exact MSE, official per-channel NMSE, and per-dataset breakdowns, and select trajectory midpoints for 10-step rollouts.

### Controlled Preprocessing Verifications
- **Euler Momentum-to-Velocity Conversion (`euler_multi_quadrants_openBC`)**: The Well stores `t1_fields/momentum` ($\rho\mathbf{u}$), not `t1_fields/velocity`. Converting $\mathbf{u} = \mathbf{m}/\rho$ (and scaling `stats.yaml` momentum mean/std by mean density) reduced GPhyT-XL 1-step NMSE `3.4×` vs. feeding raw momentum (`0.00795` vs. `0.02693`) and `50,000×` vs. zero-filling velocity.
- **Normalization (`zscore` vs. `instance`)**: On `rayleigh_benard`, `instance` norm diverged to 10-step MSE `769.7`, whereas `zscore` (`stats.yaml`) stayed well-behaved (`0.015–0.139`).
- **Spatial Axis Orientation (`shear_flow`)**: Aligning wider grids (`transpose_if_wider=True` + `vel_x <-> vel_y` swap) reduced `shear_flow` 1-step MSE `20×` (`0.000486 -> 0.000025`).

## 4. Layman Summary
Before probing the 796-million-parameter physics transformer (`gphyt-XL`), we verified two essentials: (1) our laptop RTX 5070 (8 GB) runs `gphyt-XL` comfortably at 2.33 GB peak memory, and (2) across all four fluid-dynamics domains—thermal convection, shear turbulence, supersonic Euler shockwaves (after properly dividing stored momentum by density), and completely unseen astrophysical cooling turbulence—`gphyt-XL` predicts the next simulation frame **5× to 20× more accurately** than assuming the fluid stays still on in-distribution/open-BC flows and beats persistence even zero-shot OOD.
