# Run 4 Learnings: Momentum Conservation, Compositional Steering, and 36.5× Rollout Recovery

1. **Impulse vs. Sustained Steering Reveals True Learned Conservation Laws**:
   - The fact that a single-step $t=1$ perturbation to `L31 N213` persists at 96% amplitude across 9 unsteered autoregressive steps (`+0.01076 -> +0.01031`) while sustained steering ramps linearly (`+0.0108 -> +0.0801`) provides decisive physical evidence that steering modifies the *actual dynamical fluid state* processed by GPhyT's learned PDE integrator, not merely a cosmetic output artifact.
2. **Compositional Pair Additivity (`0.980` & `1.040`)**:
   - Both the Layer-9 twin simulation-clock neurons (`L9 N4765 + L9 N1899`) and the Layer-26 opposing vorticity neurons (`L26 N3787 - L26 N886`) compose linearly with ~100% additivity, opening the door to multi-neuron physical control dashboards.
3. **Why Lightweight Recovery Fine-Tuning Works So Dramatically (`41.49× -> 1.14×`)**:
   - Pretrained `gphyt-S` suffers 10-step error accumulation when 90% of activations are mean-ablated (`41.49×`), yet 120 steps (~45 seconds on RTX 5070!) of masked fine-tuning recalibrates residual scales so 10% active native neurons reproduce nearly the full 10-step dense physics trajectory (`1.138×`), confirming Goodfire's fine-tuned sparsity recovery claim in continuum PDEs.
