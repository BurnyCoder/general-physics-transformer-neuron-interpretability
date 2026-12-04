# Experiments Index & Summary

**Last Updated:** 2026-12-04  
**Status:** Pre-registration phase (no experiments executed yet). This document will be updated automatically and manually after each completed experiment run, with per-experiment reports stored in `reports/experiments/<run_id>/experiment.md`.

---

## Key Terms Explained (Layman & Technical)

- **Physics Foundation Model (GPhyT)**: A single Transformer neural network trained on 1.8 TB of fluid and thermal physics simulations so that, given 4 recent snapshots ("physics prompt"), it predicts how the physical fields evolve next without being told the governing differential equations.
- **Native MLP Neuron**: One individual scalar hidden unit inside a Transformer block's feedforward network (`Linear -> GELU -> Linear`). Rather than treating the network as an opaque vector space, we study each individual neuron on its own terms.
- **Functional Sparsity (Top-$K$ / Percentile-Band Ablation)**: Testing whether a model still predicts physics accurately when we turn off (replace with average value) 80–95% of the weakest neuron activations at every step—leaving only the strongest firing neurons active.
- **Privileged Basis & Random Orthogonal Control**: Checking whether the network's *actual* neuron axes are special, by randomly rotating the hidden space (keeping geometry and energy identical) and checking whether sparsity and interpretability collapse in the rotated coordinates.
- **Direct Field Lens**: Because GPhyT maps Transformer tokens back to pixels with a single linear layer (`LinearDetokenizer`), each neuron's output weights project directly to a $16 \times 16 \times 5$ "stamp" showing what pressure/density/velocity change it directly writes.
- **Computational Subcircuits & Modes**: Grouping the occasions when a neuron fires based on *which earlier components drove it* (Taylor attribution) and *which later neurons read it*, then clustering those profiles (Leiden community detection) to count how many distinct "jobs" (modes) a neuron performs.
- **Sparse Autoencoder (SAE)**: A separate auxiliary neural network trained to rewrite hidden activations into a larger sparse dictionary—the dominant alternative baseline to native neuron analysis.
- **Causal Neuron Steering**: Actively turning a single native neuron up or down (globally or inside one local patch of the fluid) during simulation and measuring whether a specific physical phenomenon (e.g., vortex spin, shock sharpness, convection speed, time-step rate) changes cleanly and monotonically compared to equally strong random perturbations.

---

## Summary Table of Executed Runs & Baselines

*(Populated automatically from `results/` once Run 0 begins; see [../planned-runs.md](../planned-runs.md) for the complete preregistered run matrix.)*

| Run ID | Model & Precision | Architecture / Basis | Objective / Task | Data Domains | Primary Metric | Control / Baseline Comparison | Status | Report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0.1 | `gphyt-XL` target (fallback `L/M/S`) | GPhyT (Dense GELU) | VRAM fit & Main Model lock | Synthetic + Well splits | Peak VRAM (GB) | — | In Progress | — |
| R0.2 | Main Model | GPhyT intact | Baseline 1-step & rollout fidelity | 4 Well datasets | NMSE / VRMSE | `arXiv:2509.13805` Table 2/3 | In Progress | — |
| R1A.1–R1A.2 | **Main Model** | Native GELU neurons | **FIRST EXP: Neuron Finding & Causal Steering** | 4 Well + OOD + Synthetic PDEs | Monotonicity $\rho$, $z$-score, locality, OOD transfer | $M=30$ norm-matched random neurons & random dirs | Planned | — |
| R1B.1–R1B.5 | **Main Model** | Native GELU neurons | Already-Clean Sparsity, Rotation, Census, Subcircuits, Recovery | 4 Well datasets | NMSE ratio, AUROC, Recovery, Leiden modes | Random-$K$, Orth-$Q$, PCA, Random dirs | Planned | — |
| R2.1–R2.3 | `S`, `M`, `L`, `XL` | Native GELU neurons | Cross-scale cleanliness test | 4 Well datasets | Scale correlation $\rho$ | Matched per-scale controls | Planned | — |
| R3.1–R3.3 | Main (+ `M`) | BatchTopK SAE & Lasso Probes | Dictionary & probe baselines | 4 Well datasets | Near-copy frac, FVU, Steering $d$ | Native neurons (3 seeds) | Planned | — |
| R4.1–R4.2 | Main (+ `S`) | Ablations & Recovery FT | Mechanism & design ablations | 4 Well datasets | $\Delta$ NMSE / $\Delta$ Steering | Main configuration | Planned | — |
