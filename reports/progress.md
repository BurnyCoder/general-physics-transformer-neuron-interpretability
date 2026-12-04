# Research Progress Log

**Last Updated:** 2026-12-04 23:52 CET  
**Completion Estimate:** ~55% overall (Stages 0–2, Run 0, Experiment 1A COMPLETE; Experiment 1B 80% done — R1.1, R1.2, R1.3 finished, R1.4/R1.5 running now)

---

## Current Status

- **Done**:
  - **Stage 0–2 (Scaffolding, Literature/SoTA Review, Locked Preregistration, Modular Engine & TDD Suite, PRs #1–#4)**: Public GitHub repo, GitHub Pages live site, HF collection, 13/13 unit tests passing, local FastAPI metrics dashboard running at `http://127.0.0.1:8765`.
  - **Run 0 (Hardware Lock & 3-Domain Baseline, PR #5)**: Locked **`gphyt-XL` (`bfloat16`, 795.8M params, 32L, 163,840 MLP neurons)** at **2.334 GB peak VRAM**; verified intact baseline MSE beating persistence across all 3 Well domains (`0.085×`, `0.124×`, `0.850×`); downloaded all 4 cross-scale checkpoints (`S, M, L, XL`) and **32 real Well trajectories** (15 `rayleigh_benard`, 8 `shear_flow`, all 9 `turbulent_radiative_layer_2D`).
  - **Experiment 1A (FIRST EXPERIMENT — Neuron Finding & Causal Steering on `gphyt-XL`, PR #6 + HF Dataset)**: Completed full 32-layer screening, Validation freezing of 21 distinct neurons, confirmatory Held-Out ID + 9-trajectory Zero-Shot OOD + Analytical PDE probes, developed-flow 6-panel PNGs & GIFs, and independent audit ([audit-exp1a.md](reviews/audit-exp1a.md)). Archived raw results & rollout NPZs to Hugging Face dataset `BurnyCoder/gphyt-xl-neuron-atlas`.
  - **Experiment 1B (`run1_clean` on `gphyt-XL` — Sub-pillars R1.1, R1.2, R1.3 DONE)**:
    - `run1_sparsity_XL.json` (1-step & 10-step Top-$K$ + percentile-band sparsity vs. Orth-$Q$, PCA, Random-$K$, Complement across 9 held-out trajectories).
    - `run1_rotation_XL.json` (Cayley rotational recovery on `L6, L16, L27`).
    - `run1_census_XL.json` + `.npz` (Full 163,840-neuron census across all 32 layers).
- **Doing Right Now**:
  - **`task-662`** is finishing the final sub-pillars of **Experiment 1B (`R1.4` Linearized-LayerNorm Taylor Subcircuits & Leiden Modes + `R1.5` Held-Out Detection AUROC & Causal Ablation-Damage Recovery)** on `gphyt-XL` (66% GPU util, 4.9 GB VRAM; ~5–10 minutes remaining).
- **Not Done Yet / Planned Next**:
  1. Finish Experiment 1B (`R1.4/R1.5`), generate figures, write Experiment 1B report + independent Phase-1 audit, merge PR #7, sync to HF (~15 min).
  2. **Run 2 (Cross-Scale Cleanliness)**: Run `run2` on `gphyt-S` (7.5M), `gphyt-M` (106M), and `gphyt-L` (367M) vs. `gphyt-XL` (796M) to test Goodfire's scale-cleanliness trend H3c (~20–30 min total across all 3 smaller scales; push & audit after each).
  3. **Run 3 (Trained Baselines & HF Model Upload)**: Train 3-seed BatchTopK SAEs (`4×` overcomplete, $k \in \{16, 32, 64\}$) on `gphyt-XL` (`L6, L16, L27`) + Sparse Linear Probes (`arXiv:2606.11657`), evaluate Goodfire near-copy fraction & head-to-head steering vs. native neurons (H4), upload checkpoints to Hugging Face collection (~45–60 min).
  4. **Run 4 (Controlled Ablations & Rollout Recovery)**: Zero vs. mean ablation, GELU positive tail vs. negative trough, clamp vs. add steering, single-neuron vs. top-5 circuit steering, plus lightweight Top-10% recovery fine-tune on `gphyt-S` (~30–45 min).
  5. **Stage 4 (Publication Paper, X/Twitter Overview Visual, Final UI & Red-Team Audit)**: Compile arXiv/NeurIPS LaTeX PDF (`reports/paper.pdf`) via local MiKTeX `pdflatex`, generate whole-paper X/Twitter infographic, update `README.md` & GitHub Pages, complete final independent red-team audit (~45–60 min).

## Positive & Negative Results So Far

### Positive Results
- **Hardware Fit (Run 0)**: Largest checkpoint `gphyt-XL` (`bfloat16`, 795.8M params) fits in **2.334 GB peak VRAM** on RTX 5070 8 GB.
- **Causal Single-Neuron Steering (Exp 1A — H6 CONFIRMED)**:
  - **4 strict H6 local passes (`PASS_LOCAL`)**: `L31 N213 -> vel_y` ($z=+15.61$, **`OOD_z=+64.71`**), `L31 N445 -> vel_x` ($z=+14.80$, **`OOD_z=+30.14`**), deep **`L26 N3317 -> vel_x`** ($z=-14.27$, `78.5%` locality, **`OOD_z=-10.43`**), deep **`L27 N792 -> vel_y`** ($z=+13.74$, `75.3%` locality, **`OOD_z=+10.81`**).
  - **Opposing Layer-26 Vorticity Pair**: `L26 N3787` (`PASS_BCAST`, $z=+12.37$, `49.5%` locality, **`OOD_z=+9.03`**, ablation $z=-81.8$) & `L26 N886` ($z=-16.09$, `78.8%` locality, **`OOD_z=-13.48`**).
  - **Twin Layer-9 Global Simulation-Clock / $\Delta t$ Dials**: `L9 N4765` ($z=+16.45$ vs random neurons, $z=+14.76$ vs random dirs, **`OOD_z=+7.08`**, natural activation tracks analytical $\Delta t \in \{1,2,4,8\}$ at **$\rho=+1.00$**) & `L9 N1899` ($z=+15.30$, `OOD_z=+6.55`).
- **Functional Sparsity & Privileged Basis Over Random Rotations (Exp 1B R1.1 — H1 CONFIRMED, H2a PARTIALLY CONFIRMED)**:
  - Retaining only **Top-20%** native neurons (ablating 80% across all 32 layers) gives **`1.002×`** intact 1-step NMSE (vs. `2.278×` random orthogonal $Q$, `12.095×` random-$K$, `21.37×` complement) and actually **improves 10-step rollout NMSE to `0.386×`** (67× better than random orthogonal $Q$ at `25.86×` and 25,000× better than random-$K$ at `9,789×`!).
  - Retaining only **Top-10%** native neurons gives **`1.476×`** 1-step NMSE (passing preregistered $\le 1.5\times$) vs. **`4.160×`** for random orthogonal $Q$ (`p_adj = 0.0137`, winning 9/9 trajectories) and **`32.425×`** for random-$K$.
- **Modest Cayley Rotational Recovery (Exp 1B R1.2)**: Early/mid layers recover above random null (`L6`: `0.2677` vs `0.2403`, $p=0.0196$; `L16`: `0.2701` vs `0.2403`, $p=0.0196$).

### Negative / Nuanced Results
- **PCA Beats Native Neurons at Extreme Sparsity ($K \le 10\%$, Exp 1B R1.1 — H2a nuance)**: PCA achieves `1.021×` at `K=10%` and `1.179×` at `K=5%` vs. native `1.476×` and `3.505×`, showing strong low-rank POD correlation across dense-GELU physics neurons.
- **No Global Average Linear-Correlation Advantage Over Random Directions (Exp 1B R1.3 — H3a NEGATIVE)**: Across all 163,840 neurons, mean peak observable correlation is **`0.3877` (native) vs. `0.4065` (random orthogonal directions), $p=1.0$**, echoing Walrus's "Murky Physics" (`arXiv:2606.11657`) on *average* linear selectivity despite massive causal privilege in Top-$K$ dynamics and single-neuron steering!
- **Late Layer 27 Cayley Rotation Null (Exp 1B R1.2)**: `L27` rotational kurtosis recovery (`0.2440` vs null `0.2403`, $p=0.0784$) is not statistically significant.
- **Early-Layer Global Broadcast & Incompressible-to-Compressible Sign Flips (Exp 1A)**: Early/mid neurons (`L0–L24`) broadcast globally (`loc = 6.8%–16.6%`, failing strict C4 $\ge 60\%$ confinement), and compressible observables (`abs_divergence`) fail or flip sign between incompressible ID and compressible OOD (`L24 N1574` fails ID at $z=-0.72$ despite `OOD_z=+15.89`).
- **Preprocessing Sensitivity (Run 0)**: Per-sample `instance` norm diverges catastrophically (`10-step MSE = 769.7` vs `0.0154` for `zscore`); unaligned axes hurt `shear_flow` by `20×`.

## Completed vs. Current vs. Planned Runs (And How They Differ)

| Run | Model(s) | Status | What It Tests / Trains | How It Differs From Completed Runs |
| :--- | :--- | :--- | :--- | :--- |
| **Run 0** | `gphyt-XL` (pretrained, `bf16`) | **Done** | Hardware VRAM lock + 3-domain intact baseline MSE | Foundation sanity check (no interpretability interventions) |
| **Exp 1A (`run1_steer`)** | `gphyt-XL` (pretrained, `bf16`) | **Done** | Single-neuron gradient screening, causal steering ($M=30$ controls), zero-shot OOD, analytical PDEs | **Causal single-unit intervention** (steering/patching) rather than global basis sparsification |
| **Exp 1B (`run1_clean`)** | `gphyt-XL` (pretrained, `bf16`) | **Running (80% done)** | Global Top-$K$ sparsity, PCA/Orth-$Q$ privilege, Cayley rotation, 163k-neuron census, Taylor subcircuits & Leiden modes, AUROC & recovery | Tests **population-level basis cleanliness** across all 163,840 neurons (no auxiliary training) |
| **Run 2 (`run2`)** | `gphyt-S` (7.5M), `M` (106M), `L` (367M) vs. `XL` (796M) | **Planned** | Cross-scale cleanliness (Top-$K$, census, rotation across 4 model sizes) | Varies **model scale (100× params)** to test Goodfire's scale-cleanliness law (H3c) |
| **Run 3 (`run3`)** | **Newly trained** 3-seed BatchTopK SAEs + Lasso Sparse Probes on `gphyt-XL` (`L6, L16, L27`) | **Planned** | First **trained** auxiliary models: SAE near-copy check, unique-direction ablation, head-to-head steering vs. native neurons | **Trains new sparse dictionaries & linear probes** (previous runs evaluated frozen pretrained GPhyT weights only) |
| **Run 4 (`run4`)** | `gphyt-XL` ablations + **fine-tuned** Top-10% `gphyt-S` | **Planned** | Zero vs. mean ablation, GELU sign split, clamp vs. add, multi-neuron circuit steering, lightweight sparsity-recovery fine-tune | Isolates **architectural/methodological confounders** and tests post-sparsification weight recovery |
