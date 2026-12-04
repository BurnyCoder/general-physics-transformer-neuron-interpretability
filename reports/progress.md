# Research Progress Log

**Last Updated:** 2026-12-04 23:09 CET  
**Completion Estimate:** ~45% overall (Run 0 & Experiment 1A COMPLETE and audited; Experiment 1B launching next)

---

## Current Status

- **Done**:
  - **Stage 0–2 & Run 0 (PRs #1–#5 merged to `main`)**: Locked **`gphyt-XL` (`bfloat16`, 795.81M params, 32L, 163,840 MLP neurons)** at **2.334 GB peak VRAM**; verified intact baseline MSE beating persistence on all 3 Well domains; downloaded all 4 cross-scale checkpoints (`S`, `M`, `L`, `XL`) and **32 real Well trajectories** (15 `rayleigh_benard`, 8 `shear_flow`, all 9 `turbulent_radiative_layer_2D`).
  - **Experiment 1A (FIRST EXPERIMENT — Finding & Causally Steering Native Neurons on `gphyt-XL`)**:
    - Screened all 163,840 neurons on Discovery, froze 21 distinct candidates across Layers 0–31 on Validation (zero test peeking), validated every candidate on Held-Out ID + 9-trajectory Zero-Shot OOD (`turbulent_radiative_layer_2D`) + controlled analytical PDE counterfactuals, ran independent red-team audit ([audit-exp1a.md](reviews/audit-exp1a.md)), and generated 6-panel developed-flow steering cards + animated rollout GIFs.
    - **H6 CONFIRMED**: **4 strict local H6 passes** (`L31 N213`, `L31 N445`, deep `L26 N3317`, deep `L27 N792`; `OOD_z` up to **`+64.71`**!), **1 deep semi-local vorticity knob** (`L26 N3787`, `49.5%` locality, `OOD_z = +9.03`, paired with opposing `L26 N886` `78.8%`, `OOD_z = -13.48`), and **twin Layer-9 global simulation-clock / $\Delta t$ dials** (`L9 N4765` $z=+16.45$, `OOD_z=+7.08`, natural $\Delta t$ activation Spearman $\rho=+1.00$; `L9 N1899` $z=+15.30$).
    - **Honest negative/nuanced results**: Early/mid layers (`L0–L24`) act as global broadcast dials (`loc = 6.8%–16.6%`) failing strict C4 spatial confinement; `abs_divergence` exhibits incompressible-to-compressible sign inversion (`L24 N1574` fails ID at $z=-0.72$ despite `OOD_z=+15.89`).
- **In Progress**:
  - Finalizing developed-flow steering cards & pushing Experiment 1A PR #6 to `main` (auto-updating GitHub Pages!).
  - Next immediately: **Experiment 1B (`run1_clean` on `gphyt-XL` across all 32 Well trajectories)** with GPU-accelerated QR/PCA (420× faster orthogonal controls!).
- **Not Done Yet / Planned Next**:
  - **Experiment 1B (`run1_clean`)**: Top-$K$ & percentile-band sparsity (1-step & 10-step) vs Orth-$Q$, PCA, Random-$K$, Complement; Cayley rotation recovery; full 163,840-neuron census; LayerNorm Taylor subcircuits & Leiden modes; held-out Detection AUROC & Causal Ablation-Damage Recovery (~15–20 min GPU).
  - **Run 2 (Cross-Scale Cleanliness)**: `gphyt-S`, `gphyt-M`, `gphyt-L` vs `gphyt-XL` (H3c).
  - **Run 3 (Trained Baselines & HF Upload)**: 3-seed BatchTopK SAEs + Sparse Linear Probes (`arXiv:2606.11657`), head-to-head steering & Goodfire near-copy check (H4); upload SAEs, probes, and Neuron Atlas dataset to Hugging Face collection.
  - **Run 4 (Controlled Ablations & Rollout Recovery)**: Zero vs mean ablation, GELU sign split, clamp vs add, circuit vs single steering, lightweight Top-10% recovery check.
  - **Stage 4**: Compile arXiv/NeurIPS LaTeX PDF (`reports/paper.pdf`), X/Twitter whole-paper overview figure, polished GitHub Pages UI, and final independent red-team audit.
