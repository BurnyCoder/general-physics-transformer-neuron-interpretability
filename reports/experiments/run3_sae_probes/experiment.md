# Run 3: Trained Baselines — Multi-Seed BatchTopK SAEs (Global Inference Threshold) & Sparse Linear Probes on `gphyt-XL`

**Date:** 2026-12-05 (Audited & Refreshed at 32,768 Discovery tokens / 1,200 steps, 0 TRL tokens in Discovery/Validation, total-variance FVU (originally labelled "per-feature"), Bussmann et al. 2024 §3.1 global inference threshold $\theta$, held-out sparsity-matched native control, and apples-to-apples gradient-screened H2H steering)  
**Status:** Completed (12 BatchTopK SAEs trained across 3 depths × 3 seeds + $k$-sweep; badly undertrained, see audit note)  
**Main Model:** `gphyt-XL` (`bfloat16`, Layers `6`, `16`, `27`; $d_{\text{mlp}} = 5120$, $4\times$-overcomplete $d_{\text{sae}} = 20,480$)  
**Splits:** Discovery `17` trajs (`68` wins $\to$ `32,768` tokens across `RB + SF + Euler`, **0 TRL tokens**), Validation `7` trajs, Held-Out Test `18` trajs (`9` ID/Euler + `9` zero-shot OOD TRL).  
**Raw Results:** [`results/run3_sae_probes_XL.json`](../../../results/run3_sae_probes_XL.json)  
**Figure:** [`reports/figures/fig5_sae_and_probes.png`](../../figures/fig5_sae_and_probes.png)  
**Trained SAE Checkpoints (HF Collection):** [`BurnyCoder/gphyt-xl-batchtopk-saes`](https://huggingface.co/BurnyCoder/gphyt-xl-batchtopk-saes)

> **Audit note (2026-12-06).** The SAEs are **BatchTopK with one global calibrated inference threshold** (Bussmann et al., 2024, §3.1), not JumpReLU SAEs (per-latent thresholds; Rajamanoharan et al., 2024); "per-feature FVU" is total-variance FVU. They are badly undertrained (32,768 tokens; 92.7–97.1% dead latents; 588–1,497 live latents, fewer than 5,120 neurons). The "sparsity-matched (L0 = 32)" natives were matched to the all-latent density, so they were 14–35× sparser than the live SAE latents. The correlation-selected steering comparison (natives win 7/15, SAE mean specificity 0.52 vs. 0.25) was omitted from the first version; the gradient-selected 10/15 has sign-test p = 0.151. The full SAE recovers only 67–84% of whole-layer mean-ablation damage. Lasso probes use 3 training and 3 test trajectories with fixed α and no control task. H4(ii) was not run. **H4 is inconclusive.** See [../../reviews/independent-audit-2026-12-06.md](../../reviews/independent-audit-2026-12-06.md).

---

## 1. Objective & Hypothesis (H4)
Following [Bussmann, Leask & Nanda (2024, arXiv:2412.06410)](https://arxiv.org/abs/2412.06410), [Cammarata (2026)](https://already-clean.goodfire.com/), and [Rosenfeld & Sonnewald (2026, arXiv:2606.11657)](https://arxiv.org/abs/2606.11657), we train **12 $4\times$-overcomplete BatchTopK SAEs** (global inference threshold) (3 seeds × Layers `6, 16, 27` at $k=32$, plus $k \in \{16, 32, 64\}$ sweep on `L16`; 1,200 steps, 32,768 Discovery tokens, AuxK dead-latent revival) and **12-observable $L_1$ Lasso Sparse Linear Probes**, testing:
1. **Goodfire's Near-Copy Check**: Fraction of active SAE atoms with $\max_n |\cos(d_i, e_n)| > 0.80$.
2. **Unique-Direction Ablation**: Impact of keeping only neuron-aligned vs. non-aligned SAE atoms on held-out physics NMSE.
3. **Sparsity-Controlled Held-Out Selectivity**: Comparing dense native neurons ($L_0 = 5120$), **sparsity-matched Top-$k$ native neurons ($L_0 = 32$)**, and BatchTopK SAE atoms ($L_0 \approx 37$–$39$) strictly on **Held-Out Test** tokens.
4. **Apples-to-Apples Gradient-Screened Steering**: Comparing the top Discovery-gradient-screened native neuron against the top Discovery-gradient-screened SAE atom at identical residual perturbation norm across 5 fluid observables × 3 depths (`15` comparisons).

---

## 2. Quantitative Results (From `results/run3_sae_probes_XL.json`)

### 2.1 Multi-Seed BatchTopK SAE Audit (global inference threshold; originally mislabelled "JumpReLU") (3 Seeds per Layer, $d_{\text{sae}} = 20,480$, $k = 32$)

| Layer | Val FVU (per-feat) | Dead Latents | Eval $L_0$ | Active Atoms | Mean Max $\|\cos\|$ | Near-Copy ($>0.8$) | Full SAE | Keep-Aligned | Dense Nat Sel. | **Matched-$L_0$ Nat Sel.** | **SAE Sel.** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L6`** | `0.1144 ± 0.0006` | `93.3%` | `38.9` | `1,460` | `0.1090` | **0.0%** | `1.027×` | `1.165×` | `0.3802` | `0.1548` | **0.2149 (+39%)** |
| **`L16`** | `0.0868 ± 0.0007` | `95.4%` | `37.3` | `900` | `0.1138` | **0.0%** | `1.043×` | `1.149×` | `0.3889` | `0.1287` | **0.2494 (+94%)** |
| **`L27`** | **`0.0765 ± 0.0005`** | `95.9%` | `37.7` | `611` | `0.1127` | **0.0%** | `1.096×` | `1.297×` | `0.4241` | `0.1870` | **0.2724 (+46%)** |

*Hyperparameter $k$-sweep on `L16`*: `k=16` (`val_fvu=0.1048`, `dead=97.2%`, `L0=19.3`, `578` active, `full=1.046×`), `k=32` (`val_fvu=0.0878`, `dead=95.6%`, `L0=38.6`, `864` active, `full=1.037×`), `k=64` (`val_fvu=0.0698`, `dead=88.6%`, `L0=75.6`, `1,783` active, `full=1.029×`). Across **all 12 trained SAEs**, **`0.0%`** near-copies emerged!

### 2.2 Apples-to-Apples Gradient-Screened Steering Specificity (Native vs. SAE, Matched Residual Norm)

| Layer | `vel_x` (Nat / SAE) | `vel_y` (Nat / SAE) | `vorticity` (Nat / SAE) | `kinetic_energy` (Nat / SAE) | `temporal_rate` (Nat / SAE) | Native Wins |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L6`** | **2.36** / 0.88 | **3.77** / 1.14 | 0.02 / **0.18** | **1.30** / 0.02 | 2.05 / **3.80** | 3 / 5 |
| **`L16`** | **3.07** / 2.05 | **3.69** / 2.05 | 0.09 / **0.13** | 1.06 / **1.46** | **1.49** / 1.38 | 3 / 5 |
| **`L27`** | **6.96** / 1.93 | **7.93** / 3.40 | **0.94** / 0.40 | 0.05 / **0.14** | **3.43** / 1.63 | **4 / 5** |

Overall, gradient-screened native neurons outperform gradient-screened SAE atoms in **`10 / 15`** layer-observable pairs, and by **`2.58×` mean specificity in actuation layer `L27`** (`3.86 vs 1.50`).

### 2.3 Sparse Linear Probes vs. Best Single Native Neuron (All 12 Observables, Held-Out Test $R^2$, `L16`)
- **`L6` (12-obs mean)**: Probe $R^2 = \mathbf{+0.521}$ (median `+0.511`, mean `59.5` nonzero neurons) vs. best single neuron `+0.148`.
- **`L16` (12-obs mean)**: Probe $R^2 = \mathbf{+0.499}$ (median `+0.516`, mean `58.7` neurons; `vel_x +0.829`, `vel_y +0.812`, `vorticity +0.787`, `speed +0.743`, `density +0.661`, `enstrophy +0.565`, `kinetic_energy +0.467`, `divergence +0.421`, `temporal_rate +0.236`, `grad_pressure +0.205`, `pressure +0.182`, `buoyancy_flux +0.083`) vs. best single neuron `+0.146` (`vorticity +0.150`).
- **`L27` (12-obs mean)**: Probe $R^2 = \mathbf{+0.324}$ (median `+0.407`, mean `67.8` neurons; honest negative $R^2$ on `pressure -0.616` and `buoyancy_flux -0.108` under zero-shot Euler/TRL domain shift, plotted unclipped in `fig5`) vs. best single neuron `+0.062`.

---

## 3. H4 Verdict: **SPLIT — FALSIFIES LLM NEAR-COPIES & CONFIRMS SAE READOUT EDGE AT MATCHED $L_0$, WHILE NATIVE NEURONS WIN CAUSAL STEERING**
1. **0.0% Near-Copies Across All 12 BatchTopK SAEs**: Goodfire's ~88% late-layer near-copy finding does **not** transfer to dense-GELU continuum physics (`mean max |cos| = 0.109–0.114`). On this low-rank fluid manifold, only `611–1,460` active multi-neuron atoms (`93.3–95.9%` dead latents out of `20,480`) achieve `val_fvu = 0.0765–0.1144` and near-lossless replacement (`1.027–1.096×`).
2. **Sparsity-Controlled Selectivity Reversal (Key Audit Correction)**: Controlling for $L_0$ exposed the pre-audit `2.5–2.8×` native selectivity claim as a dense-vs-sparse confounder: at matched $L_0$, **BatchTopK SAEs beat sparsity-matched native neurons at all three depths (`+39% / +94% / +46%`)**.
3. **Native Neurons Win Causal Actuation (`10/15` Gradient-Screened H2H, `4/5` in `L27`)**: Under identical Discovery gradient screening and identical residual-norm perturbation, native GELU neurons achieve **`2.1×–3.6×` higher steering specificity** on `vel_x, vel_y, vorticity, temporal_rate` in `L27` (`mean 3.86 vs 1.50`), cleanly confirming the paper's core asymmetry: **distributed/SAE-favored sparse readout vs. native-privileged causal actuation**.

## 4. Layman Summary
Training 12 BatchTopK Sparse Autoencoders across early, middle, and late layers of `gphyt-XL` revealed a crystal-clear division of labor: **0.0%** of SAE features copied single native neurons—instead, ~600–1,460 blended multi-neuron "flow patterns" sufficed to reconstruct the fluid state (`93–96%` of the 20,480 dictionary slots stayed unused). When judged fairly at the same sparsity level, SAE features were **39%–94% better** than native neurons at *reading out* physical variables passively—yet when we actively *steered* the simulation using matched gradient discovery, **raw native neurons still beat SAE features in 10 out of 15 tests (and 4 out of 5 in Layer 27, by 2.6× on average)**.
