---
license: mit
tags:
  - mechanistic-interpretability
  - sparse-autoencoder
  - physics-foundation-model
  - gphyt
---

# GPhyT-XL BatchTopK Sparse Autoencoders (undertrained baseline)

Twelve 4×-overcomplete (5,120 → 20,480) sparse autoencoders trained on post-GELU MLP activations of **GPhyT-XL** ([Wiesner et al., 2025](https://arxiv.org/abs/2509.13805)) at layers 6, 16 and 27. They served as the trained baseline (H4) in a preregistered study of native-neuron interpretability. **They are badly undertrained, so treat them as a weak baseline, not as a reference dictionary.**

> **Correction (2026-12-07).** An earlier version of this card called these "JumpReLU BatchTopK" SAEs. They are BatchTopK SAEs ([Bussmann, Leask & Nanda, 2024, §3.1](https://arxiv.org/abs/2412.06410)) with **one global calibrated inference threshold**, not JumpReLU SAEs, which learn per-latent thresholds ([Rajamanoharan et al., 2024](https://arxiv.org/abs/2407.14435)). The reported FVU is total-variance FVU, not per-feature FVU.

## Files

- **Current (v2), 12 files:** `sae_XL_L{6,16,27}_exp4_k32_s{0,1,2}_v2.pt` (3 layers × 3 seeds, $k = 32$) and the layer-16 $k$ sweep `sae_XL_L16_exp4_k{16,32,64}_sweep_v2.pt`.
- **Legacy (v1), 3 files:** `sae_XL_L{6,16,27}_exp4_k32_s0.pt`, from the first, smaller training run. Superseded; kept for reproducibility of the 2026-12-05 version.

Training data: Discovery-split activations from `rayleigh_benard`, `shear_flow` and `euler_multi_quadrants_openBC`. The out-of-distribution `turbulent_radiative_layer_2D` was excluded from training.

## Health and results (generated from `results/run3_sae_probes_XL.json` and `results/audit_reanalysis_XL.json`)

<!-- BEGIN GENERATED:sae_health -->
- **Training budget:** 32,768 tokens per SAE, far below standard SAE budgets, so these SAEs are badly undertrained.
- **Dead latents:** 92.7–97.1%; **live latents:** 588–1,497 per SAE, fewer than the layer's 5,120 native neurons.
- **Replacement fidelity:** swapping the layer for the full SAE recovers 67–84% of the damage of whole-layer mean ablation (not "near-lossless").
- **Biased selectivity baseline:** the "sparsity-matched" natives were matched to the all-latent density, so they were 14–35× sparser than the live SAE latents.
- **Steering vs. native neurons:** gradient-selected natives win 10/15 pairs (one-sided sign test p = 0.151); correlation-selected natives win 7/15 (mean specificity 0.25 native vs. 0.52 SAE). **H4 is inconclusive.**
<!-- END GENERATED:sae_health -->

Per-layer numbers (validation FVU, dead fraction, near-copy fraction, selectivity) are in [`reports/tables/generated_tables.md`](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/reports/tables/generated_tables.md).

## Links

- Code and paper: [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)
- Results dataset: [BurnyCoder/gphyt-xl-neuron-atlas](https://huggingface.co/datasets/BurnyCoder/gphyt-xl-neuron-atlas)
- Author: Libor "Burny" Burian (Hypercurious Lab)
