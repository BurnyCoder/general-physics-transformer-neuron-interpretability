# Experiments Index & Summary

**Last Updated:** 2026-12-05  
**Status:** **Phase 1 COMPLETE on `gphyt-XL`** (Run 0, Experiment 1A `H6 CONFIRMED`, and Experiment 1B `H1 CONFIRMED` / nuanced H2/H3/H5 audited in [audit-phase1.md](../reviews/audit-phase1.md)). Launching **Run 2 (Cross-Scale Cleanliness: `S`, `M`, `L` vs. `XL`)** next.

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
| R0.1 | `gphyt-XL` (`bfloat16`, 795.8M) | GPhyT-XL (32L, 163,840 GELU neurons) | VRAM fit & Main Model lock | Synthetic + Well splits | **2.334 GB** peak VRAM (under 7.2 GB) | Locks `gphyt-XL` | **Done** | [run0](run0_vram_baseline/experiment.md) |
| R0.2 | `gphyt-XL` (`bfloat16`) | GPhyT-XL intact (`zscore`, aligned axes) | Baseline 1-step & 10-step fidelity | RB, Shear Flow, OOD TRL | `0.085×` / `0.124×` / `0.850×` persistence MSE | Persistence & `instance`/unaligned ablations | **Done** | [run0](run0_vram_baseline/experiment.md) |
| R1A.1–R1A.2 | **`gphyt-XL` (`bfloat16`)** | Native GELU neurons (all 163,840) | **FIRST EXP: Neuron Finding & Causal Steering** | ID (RB+SF) + Zero-Shot OOD (TRL) + Analytical PDEs | **4 strict local H6 passes** (`L31 N213`, `L31 N445`, `L26 N3317`, `L27 N792`, `OOD_z` up to `+64.7`) + **1 semi-local vorticity** (`L26 N3787`, `OOD_z=+9.0`) + **twin L9 clock dials** (`L9 N4765`, `dt_rho=+1.00`, `z=+16.5`) | $M=30$ norm-matched random neurons & random dirs + Holm–Bonferroni | **Done (H6 Confirmed)** | [run1a](run1a_steering/experiment.md) |
| R1B.1–R1B.5 | **`gphyt-XL` (`bfloat16`)** | Native GELU neurons (all 163,840) | Already-Clean Sparsity, Rotation, Census, Subcircuits, Recovery | 32 trajs (RB + SF + TRL) | **Top-20% = `1.002×`** (10-step **`0.386×`** vs Orth-$Q$ `25.86×`!), **Top-10% = `1.476×`** vs Orth-$Q$ `4.160×`; **45×–78×** higher kurtosis; **L6 AUROC `0.781 vs 0.625`** ($p=0.00052$); **L27 Recovery `41.0% vs 25.5%`**; *Negative*: PCA `1.021×` at 10%, global mean `\|r\|` `0.388 vs 0.407`, Reader Gini null | Random-$K$, 3× Orth-$Q$, PCA, Random dirs | **Done (Audited)** | [run1b](run1b_clean/experiment.md) |
| R2.1–R2.3 | `S` (8M), `M` (112M), `L` (385M), `XL` (796M) | Native GELU neurons | Cross-scale cleanliness test (H3c) | 32 trajs (RB + SF + TRL) | **Perfect monotonic sparsity ($\rho = +1.000$)**: Top-10% `3.365× -> 2.290× -> 1.585× -> 1.377×`; Top-20% `1.608× -> 0.973×`; *Nuance*: Orth-$Q$/Native gap narrows `9.34× -> 2.90×` ($\rho=-1.00$), mean `\|r\|` flat (`0.384–0.395`) | Per-scale Orth-$Q$, Random-$K$, Complement | **Done** | [run2](run2_cross_scale/experiment.md) |
| R3.1–R3.3 | **`gphyt-XL` (`L6, L16, L27`)** | 12 trained BatchTopK SAEs (3 seeds + $k$-sweep) & Lasso Probes | Near-copy audit, unique ablation, head-to-head steering & probes (H4) | 32 trajs (RB + SF + TRL) | **0.00% near-copies** across all 12 SAEs (`mean max \|cos\| = 0.059–0.068`, `FVU = 0.064–0.134`, `full = 0.996–1.013×`); **Native 2.5–2.8× higher mean selectivity** (`0.41–0.45 vs 0.15–0.18`); Lasso probes **`R² = 0.80–0.96`** (`~70` neurons) | Native neurons (3 seeds) & single-neuron $R^2$ | **Done (Audited + HF)** | [run3](run3_sae_probes/experiment.md) |
| R4.1–R4.2 | **`gphyt-XL` + `gphyt-S`** | Controlled ablations & Top-10% recovery FT | Zero vs. Mean, GELU sign, Clamp vs. Add, Pair Circuits, Impulse vs. Sustained, Recovery FT | 32 trajs (RB + SF + TRL) | **GELU neg trough `1.12×` vs pos tail `136.8×`**; **Clamp all $\rho=+1.00$** (`L31 N213` $z=+27.7$); **Pair additivity `0.980` & `1.040`**; **`96%` impulse momentum conservation**; **`gphyt-S` 10-step recovery FT `41.49× -> 1.14×` (36.5× gain!)** | Intact dense & random controls | **Done** | [run4](run4_ablations/experiment.md) |
