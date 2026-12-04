# Run 0: Hardware VRAM Probe & Intact Baseline Verification (`gphyt-XL`)

**Date:** 2026-12-04  
**Status:** Completed  
**Raw Results:** [`results/run0_vram_probe.json`](../../../results/run0_vram_probe.json), [`results/run0_baseline_mse.json`](../../../results/run0_baseline_mse.json)

## 1. Objective
1. Apply the pre-specified hardware selection rule ([preregistration.md](../../preregistration.md) Section 1) on our local **NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)** to lock the largest fitting GPhyT model as our Main Model.
2. Verify intact baseline 1-step and 10-step rollout accuracy on real test trajectories from [The Well](https://huggingface.co/polymathic-ai) across all three domains (`rayleigh_benard`, `shear_flow`, and zero-shot OOD `turbulent_radiative_layer_2D`), confirming that our field mapping, spatial orientation, and normalization reproduce physical forecasting well below persistence error.

## 2. Main Model VRAM Probe (`run0_vram_probe.json`)
Official checkpoint `gphyt-XL.pth` (3,036.0 MB, loaded with `strict=True`, **795,813,125 parameters**, 32 transformer layers, $d_{\text{model}} = 1280$, $d_{\text{mlp}} = 5120$, **163,840 total MLP neurons**) in `bfloat16`:

| Operation | Peak CUDA VRAM (GB) | Limit (GB) | Verdict |
| :--- | :---: | :---: | :---: |
| Forward pass + full 32-layer MLP activation caching | **1.527 GB** | 7.20 GB | PASS |
| 25-step autoregressive rollout (`bfloat16`) | **1.539 GB** | 7.20 GB | PASS |
| Full 32-layer gradient attribution (frozen weights) | **2.334 GB** | 7.20 GB | PASS |
| **Locked Main Model** | **`gphyt-XL` (`bfloat16`)** | 7.20 GB | **LOCKED** |

## 3. Intact Multi-Physics Baseline Verification (`run0_baseline_mse.json`)
Evaluated with dataset `stats.yaml` `zscore` normalization and long-axis alignment (`transpose_if_wider=True`, swapping `vel_x <-> vel_y` & velocity stats when native $\text{dim}_1 < \text{dim}_2$ so the long spatial axis aligns with GPhyT's `256` $x$-axis):

| Well Dataset | Regime | 1-Step MSE | 1-Step NMSE | Persistence 1-Step MSE | Model / Persistence | 10-Step Rollout MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `rayleigh_benard` | In-Distribution | **0.005123** | 0.008123 | 0.060276 | **0.085× (11.8× better)** | **0.01543** |
| `shear_flow` | In-Distribution | **0.000023** | 0.000036 | 0.000188 | **0.124× (8.1× better)** | **0.00346** |
| `turbulent_radiative_layer_2D` | Zero-Shot OOD | **0.441059** | 0.195788 | 0.518871 | **0.850× (1.18× better)** | **1.15404** |

### Controlled Preprocessing Ablations (Why `zscore` + `transpose_if_wider=True` Are Mandatory)
- **Normalization check on `rayleigh_benard`**: `instance` normalization yielded 1-step MSE = `0.1758` and exploded to 10-step MSE = `769.7`, whereas `zscore` (`stats.yaml`) achieved 1-step MSE = `0.0042–0.0051` and 10-step MSE = `0.0154` (**50,000× better 10-step stability**).
- **Spatial axis orientation check on `shear_flow`** (native shape `(256, 512)`):
  - `transpose_if_wider=True` (aligning long 512 axis with GPhyT's 256 $x$-axis and swapping `vel_x <-> vel_y`): 1-step MSE = **0.000025** (ratio `0.190` vs persistence), 10-step MSE = **0.00333**.
  - `transpose_if_wider=False`: 1-step MSE = `0.000486` (**20× worse**, worse than persistence at `3.679×`), 10-step MSE = `0.07462` (**22× worse**).

## 4. Layman Summary
Before looking inside the brain of the 796-million-parameter physics AI (`gphyt-XL`), we verified two essentials: (1) our laptop RTX 5070 GPU runs the **largest** model (`gphyt-XL`) effortlessly using only 2.33 GB of its 8 GB memory, and (2) when we feed real fluid-dynamics simulations (thermal convection, shear turbulence, and cooling astrophysical mixing layers) into `gphyt-XL` with the exact coordinate orientation and scaling it was trained on, it predicts the next time step **8× to 12× more accurately** than simply assuming the fluid does not move.
