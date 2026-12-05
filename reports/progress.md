# Research Progress Log

**Last Updated:** 2026-12-05 01:30 CET  
**Completion Estimate:** **100% COMPLETE** (Stages 0–4, Run 0, Exp 1A, Exp 1B, Run 2, Run 3, Run 4 + R4.2 Recovery FT, Publication PDF Paper, Interactive GitHub Pages Atlas, Hugging Face Collection, and Final Independent Red-Team Audit).

---

## Completed Milestones

- **Stages 0–2 (Scaffolding, Literature/SoTA Reviews, Locked Preregistration, Modular Engine & TDD Suite — PRs #1–#4)**: Public GitHub repository, GitHub Pages live deployment, Hugging Face collection, 13/13 unit/integration tests passing, local FastAPI real-time metrics dashboard (`http://127.0.0.1:8765`).
- **Run 0 (Hardware Lock & 3-Domain Baseline — PR #5)**: Locked **`GPhyT-XL` (`bfloat16`, 795.81M params, 32L, 163,840 GELU neurons)** at **2.334 GB peak VRAM** on RTX 5070 8 GB; verified intact baseline MSE beating persistence across all 3 Well domains (`0.085×`, `0.124×`, `0.850×`); cached all 4 cross-scale checkpoints (`S, M, L, XL`) and **32 real Well trajectories** (15 `rayleigh_benard`, 8 `shear_flow`, all 9 zero-shot OOD `turbulent_radiative_layer_2D`).
- **Experiment 1A (FIRST EXPERIMENT — Neuron Finding & Causal Steering on `GPhyT-XL` — PR #6 + HF Dataset)**: Screened all 163,840 neurons, froze 21 distinct candidates on Validation, verified on Held-Out Test + Zero-Shot OOD + Analytical PDEs with $M=30$ norm-matched random neurons & random directions; exported 6-panel developed-flow cards + animated rollout GIFs; audited in [audit-exp1a.md](reviews/audit-exp1a.md).
- **Experiment 1B (`Already-Clean` Population Audit on `GPhyT-XL` — PR #7)**: Completed 1-step & 10-step Top-$K$/weak-band sparsity vs. Orth-$Q$/PCA/Random-$K$/Complement, Cayley rotational recovery (`L6, L16, L27`), full 163,840-neuron census, linearized-LN Taylor subcircuits & Leiden modes, held-out 2-observable rule AUROC, and causal ablation-damage recovery; audited in [audit-phase1.md](reviews/audit-phase1.md).
- **Run 2 (100× Cross-Scale Cleanliness `S -> M -> L -> XL` — PR #8)**: Evaluated identical sparsity, orthogonal controls, and census metrics across `S` (`7.99M`), `M` (`111.60M`), `L` (`384.89M`), and `XL` (`795.81M`), confirming H3c ($\rho = +1.000$).
- **Run 3 (12 Multi-Seed BatchTopK SAEs & $L_1$ Sparse Linear Probes — PR #9 + HF Model Repo)**: Trained 12 $4\times$-overcomplete BatchTopK SAEs (`L6, L16, L27` × 3 seeds + `L16` $k \in \{16, 32, 64\}$) + $L_1$ Lasso probes; uploaded all checkpoints to [BurnyCoder/gphyt-xl-batchtopk-saes](https://huggingface.co/BurnyCoder/gphyt-xl-batchtopk-saes); audited in [audit-phase2.md](reviews/audit-phase2.md).
- **Run 4 (Controlled Ablations & R4.2 Recovery Fine-Tune — PR #10)**: Completed zero-vs-mean ablation, GELU positive tail vs. negative trough split, hard clamping vs. additive steering, opposing/cooperative pair circuits, impulse vs. sustained momentum conservation, and 120-step Top-10% recovery fine-tuning on `GPhyT-S`.
- **Stage 4 (Publication Paper, Deterministic Macro/Table Pipeline, X/Twitter Visual, Interactive Atlas, & Final Audit — PR #11)**: Upgraded `scripts/generate_artifacts.py` to emit 240 pure-letter LaTeX macros + 7 booktabs `.tex` tables + clean architecture diagram directly from raw `results/*.json`; compiled 21-page NeurIPS/arXiv PDF (`reports/paper.pdf`, zero errors/warnings); wrote `reports/summary.md`, updated `README.md` & experiment logs, ran final independent audit ([final-audit.md](reviews/final-audit.md)), and synced all final artifacts to GitHub, GitHub Pages, and Hugging Face.

---

## Final Summary of Positive vs. Negative Results

### Positive Results
- **H6 Confirmed (Causal Single-Neuron Steering)**: `20/21` frozen candidates monotonic (`|\rho| = 1.00`); **4 strict local H6 passes** (`L31 N213` `vel_y` `OOD z=+64.71`, `L31 N445` `vel_x` `OOD z=+30.14`, deep `L26 N3317` `vel_x` `78.5%` loc, deep `L27 N792` `vel_y` `OOD spec=138.8`); deep opposing vorticity pair (`L26 N3787 / N886`, pair additivity `1.040`); twin Layer-9 global $\Delta t$ simulation clocks (`L9 N4765 / N1899`, analytical $\Delta t$ $\rho = +1.00 / -1.00$, pair additivity `0.980`).
- **H1 & H3c Confirmed (Functional Sparsity, Rollout Stabilization, & Scale Law)**: Top-20% native = `1.002×` 1-step and **`0.386×` 10-step rollout** (`67×` better than Orth-$Q$ `25.86×`, collapsing rollout error std `6×` from `0.258` to `0.043`); Top-10% = `1.476×` vs. Orth-$Q$ `4.160×` (Holm $p_{\text{adj}} = 0.0137$). Across `S -> XL`, Top-10% drops strictly monotonically `3.365× -> 2.290× -> 1.585× -> 1.377×` ($\rho = +1.000$).
- **Mechanistic Robustness & Recovery (Run 4)**: GELU positive tail carries `>99%` of compute (`1.1245×` removing negative trough vs. `136.78×` removing positive tail); hard clamping keeps $\rho = +1.00$ (`|z| ∈ [4.30, 27.70]`); `L31 N213` `t=1` impulse conserves **`95.8%`** injected momentum over 9 untouched steps; R4.2 120-step Top-10% recovery FT on `GPhyT-S` cuts 10-step error **`41.49× -> 1.138×`** (`36.5×` gain).
- **Heavy Tails & Selectivity Advantage Over SAEs**: Native neurons have `45×–78×` higher excess kurtosis (`L0: 215.6 vs 4.7`), significant `L6` detection AUROC (`0.781 vs 0.625`, $p=0.00052$), `41.0%` `L27` causal recovery, `2.5×–2.8×` higher mean physical selectivity than BatchTopK SAEs, and `6.7×` higher steering specificity on gradient-screened `L27 N792` vs. best `L27` SAE atom (`29.7 vs 4.44`).

### Negative / Falsified Results
- **PCA Beats Native Neurons at $K \le 10\%$ (H2a Nuance)**: PCA achieves `1.179×` (5%) and `1.021×` (10%) vs. native `3.505×` and `1.476×`.
- **0.0% SAE Near-Copies (H4 Near-Copy Falsified)**: Across all 12 BatchTopK SAEs (`FVU = 0.064–0.134`, `full = 0.996×–1.013×`), `0.0%` of atoms match any single native neuron (`mean max |cos| = 0.059–0.068`).
- **Global Mean Selectivity, Reader Gini, & Leiden Modes Are Null (H3a/b Falsified)**: Global mean `|r| = 0.3877` vs. `0.4065` random; reader Gini (`0.621–0.668`) and Leiden modes (`2.6–3.0`) match random ($p > 0.14$); Cayley recovery weak/null (`L27 p = 0.078`).
- **Distributed Linear Readout (`arXiv:2606.11657`)**: $L_1$ Lasso probes need `~64–95` neurons to reach `R² = 0.80–0.96` in `L16` (`vorticity`: `0.804` vs. `0.077` single neuron).
- **Early-Layer Global Broadcast & OOD Sign Flips**: `L0–L25` fail $2\times 2$ confinement (`6.8–16.6%`); `L24 N1574` fails ID ($z=-0.72$) despite OOD `+15.89`.

---

## Complete Run Ledger (All Executed Runs & How They Differ)

| Run | Model(s) | Status | What It Tested / Trained | How It Differs From Prior Runs |
| :--- | :--- | :--- | :--- | :--- |
| **Run 0** | `GPhyT-XL` (pretrained, `bf16`) | **Done** | Hardware VRAM lock (`2.334 GB`) + 3-domain intact baseline MSE | Foundation sanity check (no interventions) |
| **Exp 1A (`run1_steer`)** | `GPhyT-XL` (pretrained, `bf16`) | **Done** | All-layer gradient screen, 21-neuron $M=30$ causal steering, zero-shot OOD, analytical PDEs | **Single-unit causal actuation** (first experiment) |
| **Exp 1B (`run1_clean`)** | `GPhyT-XL` (pretrained, `bf16`) | **Done** | Top-$K$/weak-band sparsity, Orth-$Q$/PCA, Cayley rotation, 163k census, Taylor subcircuits, AUROC/recovery | **Population-level basis cleanliness** across all 163,840 neurons |
| **Run 2 (`run2`)** | `GPhyT-S, M, L, XL` (pretrained, `bf16`) | **Done** | 100× cross-scale sparsity, Orth-$Q$ gap, kurtosis, and linear selectivity | Varies **model scale (`8M -> 796M`)** on identical splits |
| **Run 3 (`run3`)** | **12 Newly Trained** BatchTopK SAEs + $L_1$ Lasso Probes (`GPhyT-XL` `L6, L16, L27`) | **Done** | 3-seed $4\times$ SAEs + $k$-sweep, near-copy/unique ablation, head-to-head steering, multi-neuron linear readout | **Trains new auxiliary dictionary & probe models** on frozen `GPhyT-XL` |
| **Run 4 (`run4`)** | `GPhyT-XL` ablations + **Fine-Tuned** Top-10% `GPhyT-S` | **Done** | Zero vs. mean, GELU sign split, clamp vs. add, pair circuits, impulse momentum conservation, 120-step recovery FT | Isolates **architectural confounders** and tests post-sparsification weight recovery |
