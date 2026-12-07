# Experiment 1B: Testing Goodfire's "Already Clean" Pillars on `gphyt-XL` (163,840 Native GELU Neurons)

**Date:** 2026-12-05 (Refreshed during Independent Scientific Audit across all 4 preregistered Well datasets, $N_{\text{test}}=18$ trajectories, real 10-step PCA rollout, $n_{\text{null}}=1000$ Lie-exp rotation, preregistered Spearman census, and unbiased `rand20` MWU subcircuit/recovery tests)  
**Status:** Completed  
**Main Model:** `gphyt-XL` (`bfloat16`, 795,813,125 params, 32 layers, 5,120 MLP neurons/layer = 163,840 neurons)  
**Corpus & Zero-Leakage Splits:** All **42 real trajectories** across all 4 preregistered Well datasets: Discovery `17` trajs (`8 RB + 4 SF + 5 Euler`), Validation `7` trajs (`3 RB + 2 SF + 2 Euler`), Held-Out Test `18` trajs (`4 RB + 2 SF + 3 Euler` + **9 strictly isolated zero-shot OOD `turbulent_radiative_layer_2D`**; `0` TRL trajectories ever enter Discovery or Validation).  
**Raw Results:** clean re-run in [`results/run1_clean_rerun/`](../../../results/run1_clean_rerun/); original [`run1_sparsity_XL.json`](../../../results/run1_sparsity_XL.json), [`run1_rotation_XL.json`](../../../results/run1_rotation_XL.json), [`run1_census_XL.json`](../../../results/run1_census_XL.json), [`run1_subcircuits_XL.json`](../../../results/run1_subcircuits_XL.json), [`run1_eval_recovery_XL.json`](../../../results/run1_eval_recovery_XL.json)  
**Figures:** [`fig1_sparsity_privileged_basis.png`](../../figures/fig1_sparsity_privileged_basis.png), [`fig2_census_depth.png`](../../figures/fig2_census_depth.png), [`fig3_subcircuits_recovery.png`](../../figures/fig3_subcircuits_recovery.png)

> **Audit note (2026-12-06).** **H1 is falsified in-distribution** under the preregistered 2.0× bound: the pooled ratio (0.970× at Top-20%) is dominated by TRL (97.5% of the denominator); the median per-trajectory ratio on the 6 ID trajectories is 68.4×, all 6 above 2.0×. **H2a holds vs. random rotations and Random-K but not vs. PCA** (native better on 7/18). **H2b passes the preregistered p-value rule** (cos 0.2525–0.2810 vs. null 0.2402, p = 1/1001); the "0% axes > 0.8" falsification below is a post-hoc rule. The "median recovery 0.000" is a zero-fill artifact. The census runs on Discovery windows and its test is a paired Wilcoxon over 32 layer means. The statement below that PCA < Native holds "in every single dataset" is corrected in place: it fails on TRL at Top-20% (native 0.89× vs. PCA 0.93×). See [../../reviews/independent-audit-2026-12-06.md](../../reviews/independent-audit-2026-12-06.md).

> **Clean re-run (2026-12-07; descriptive).** `--phase run1_clean --results-subdir run1_clean_rerun` re-ran this experiment from committed code ([`results/run1_clean_rerun/`](../../../results/run1_clean_rerun/)). `--phase run1_consistency` compared it with the files above.
> - **Reproduction.** Every number reproduces exactly (relative difference 0 over 8,121 shared numbers; census arrays byte-identical). The only exceptions are PCA and the weak-band thresholds, which now use 8,192 instead of 2,048 Discovery tokens, by design. The stray `loss_convention` key changed nothing.
> - **H1 on the preregistered per-channel NMSE** (Top-20%, developed windows): ID median 76.5×, 6/6 ID trajectories above 2.0×, pooled 2.69×. H1 stays falsified in-distribution.
> - **Other metric fixes.** The preregistered |a| ranking is worse (Top-20% pooled 1.914× vs 0.970×). Full-rank PCA beats native on 18/18 trajectories at K ≤ 10% and 12/18 at K = 20%. The final-step 10-step Top-10% ratio is 22.2×.
> - **Rotation round-trip floor** (after fixing a short-circuit that made it 1 by construction): ≈ 1.000 pooled, up to 11.6% on one 10-step trajectory.
>
> Details: [review §16](../../reviews/independent-audit-2026-12-06.md); README "Clean Re-run of Run 1".


---

## 1. Executive Summary of Preregistered Hypotheses (H1, H2, H3a/b, H5)

| Hypothesis | Preregistered Test | Audited Empirical Outcome on `gphyt-XL` ($N_{\text{test}}=18$) | Verdict |
| :--- | :--- | :--- | :--- |
| **H1 (Functional Sparsity)** | Top-$K \le 20\%$ preserves 1-step NMSE $\le 1.5\times$ intact & beats Random-$K$/Complement ($p_{\text{adj}}<0.01$) | Pooled total-field NMSE: **Top-20% = `0.970×`** (1-step) & **`1.606×`** (midpoint 10-step); **Top-10% = `1.348×`** vs. Random-10% `31.970×` & Complement `4.702×` ($W=171, r=1.00, p_{\text{adj}}=2.67\times 10^{-5}$). *Per-dataset caveat:* pooled ratio is weighted by high-error OOD `TRL` (`intact 0.127`, Top-10% `1.06×`); high-precision ID flows (`RB` `0.002`, `SF` `4e-5`) incur larger relative ratios (`20.0×`, `523×`) even at small absolute NMSE. | **CONFIRMED (Pooled; Per-Dataset Nuanced)** |
| **H2a (Privileged Basis)** | Native Top-$K$ beats 3× Haar-Random Orthogonal $Q$ AND PCA ($p_{\text{adj}}<0.01$) | Beats **Orth-$Q$** on **18/18 trajectories** at every $K$ (`1.348× vs 3.546×` at 10%; `0.970× vs 2.089×` at 20%; **10-step `1.606× vs 22.92×` — 14.3× better!**, $p_{\text{adj}}=2.67\times 10^{-5}$), AND unanimously inside every individual dataset. **HOWEVER, PCA beats Native on BOTH 1-step (`0.995× vs 1.348×` at 10%, $p=7.6\times 10^{-6}$) AND 10-step rollout (`1.225× vs 1.606×` at 20%, $p=7.7\times 10^{-3}$; `1.444× vs 11.10×` at 10%!)**. | **SPLIT** (Native $\gg$ Orth-$Q$; PCA $>$ Native) |
| **H2b (Lie-Exp $SO(d)$ Rotation)** | Kurtosis-maximizing $R \in SO(128)$ recovers native axes above $n_{\text{null}}=1000$ Haar null (`0.2402`) | `L6`: `0.2810`, `L16`: `0.2794`, `L27`: `0.2525` ($p=0.0010$), **BUT `0.0%` of axes align $>0.80$** and rotated kurtosis (`8.5–22.9`) far exceeds native (`2.9–4.0`) — optimization finds higher-kurtosis *non-native* fluid directions rather than recovering native basis vectors. | **FALSIFIED (Axis Recovery)** |
| **H3a (Global Selectivity & Purity)** | Mean peak Spearman $|\rho|$ (and Pearson $|r|$) + $>p_{95}/>p_{99}$ regime purity exceed random orth dirs | Native loses to random orthogonal directions on **Spearman $|\rho|$ (`0.4264 vs 0.4356`, $p=1.0$)**, **Pearson $|r|$ (`0.3974 vs 0.4190`, $p=1.0$)**, AND **tail purity (`p95`: $p=0.997, d=-0.53$; `p99`: $p=0.861, d=-0.25$)**. Native neurons ONLY exceed random directions in heavy-tailed excess kurtosis (`L0: 63.0 vs 2.1`; `L15: 2.58 vs -0.20`; `L31: 11.01 vs 8.54`). | **FALSIFIED ON SELECTIVITY & PURITY** (Confirmed on Kurtosis) |
| **H3b (Modes, Gini, Narrowing)** | Fewer Leiden modes, higher reader Gini, stronger tail narrowing vs. random dirs (unbiased `rand20` + MWU) | Unbiased `rand20` vs. random dirs (corrected post-GELU random Jacobian): Modes (`2.75–2.90 vs 2.75–2.88`) and Reader Gini (`0.672/0.673/0.629 vs 0.667/0.670/0.630`, $p=0.093, 0.205, 0.350$) are **null**. Nominal tail narrowing only in `L16` (`+0.183 vs +0.117`, $p=0.043$, fails Holm across 3 layers). | **FALSIFIED** (Mostly) |
| **H5 (Rule AUROC & Recovery)** | Held-out 2-observable rule **median** Detection AUROC $>0.80$ & **median** Causal Recovery $>0.30$ vs. random dirs ($p_{\text{adj}}<0.01$) | **Unbiased `rand20` AUROC is null in ALL 3 layers** (`L6: 0.676 vs 0.671 p=0.553`; `L16: 0.706 vs 0.699 p=0.428`; `L27: 0.740 vs 0.692 p=0.268`). **Median Causal Recovery is `0.000` in ALL 3 layers** (all-40 means `0.188 / 0.255 / 0.226`; unbiased `rand20` means `0.075 / 0.338 / 0.165`, all MWU $p \ge 0.073$). | **FALSIFIED** |

---

## 2. Detailed Quantitative Tables (From `results/run1_sparsity_XL.json`, $N_{\text{test}}=18$)

### 2.1 Functional Sparsity & Privileged Basis (Total-Field Energy NMSE / Intact)

| Retained $K$ | Ablated | 1-Step Native | 1-Step Orth-$Q$ | 1-Step PCA | 1-Step Random-$K$ | 1-Step Comp. | $p_{\text{adj}}$ ($Q>$Nat) | 10-Step Native | 10-Step Orth-$Q$ | 10-Step PCA (Real) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | 99% | 12.993× | 41.634× | 3.118× | 156.617× | 1.23× | `2.67e-5` | — | — | — |
| **2%** | 98% | 6.998× | 17.294× | 1.813× | 130.552× | 1.53× | `2.67e-5` | — | — | — |
| **5%** | 95% | 2.767× | 6.145× | **1.153×** | 74.602× | 2.62× | `2.67e-5` | 36.475× | 946.86× | **1.913×** |
| **8%** | 92% | 1.669× | 4.189× | **1.020×** | 44.101× | 3.74× | `2.67e-5` | — | — | — |
| **10%** | 90% | **1.348×** | 3.546× | **0.995×** | 31.970× | 4.70× | `2.67e-5` | 11.102× | 50.00× | **1.444×** |
| **20%** | 80% | **0.970×** | 2.089× | **0.960×** | 10.083× | 23.03× | `2.67e-5` | **1.606×** | 22.92× | **1.225×** |
| **50%** | 50% | **0.990×** | 1.123× | 0.983× | 3.138× | 155.37× | `2.67e-5` | 1.142× | 1.76× | **1.027×** |

*Central weak-band ablation (Goodfire Table 1 analogue, 1-step pooled)*: `p25–p75` (50% ablated) = `1.210×`; `p10–p90` (80%) = `1.545×`; `p5–p95` (90%) = `1.756×`; `p3–p97` (94%) = `2.026×`; `p1–p99` (98%) = `2.770×`.

### 2.2 Per-Dataset Disaggregation (1-Step & 10-Step @ Top-10% and Top-20%)
Because `intact_nmse` spans three orders of magnitude across domains (`SF 0.00004` vs. `RB 0.002` vs. `Euler 0.007` vs. `TRL 0.127`), reporting per-dataset ratios exposes an essential confounder hidden by pooled ratios:

| Dataset | 1-st Intact | 1-st Top-10% (Nat / $Q$ / PCA) | 1-st Top-20% (Nat / $Q$ / PCA) | 10-st Intact | 10-st Top-20% (Nat / $Q$ / PCA) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `turbulent_radiative_layer_2D` (OOD, 9) | 0.127 | **1.06×** / 2.57× / 0.94× | **0.89×** / 1.74× / 0.93× | 0.394 | **1.24×** / 17.34× / 1.18× |
| `euler_multi_quadrants_openBC` (3) | 0.007 | **8.87×** / 28.99× / 2.86× | **3.42×** / 12.84× / 1.86× | 0.086 | **3.58×** / 33.74× / 1.23× |
| `rayleigh_benard` (4) | 0.002 | **20.01×** / 59.66× / 4.77× | **5.43×** / 20.43× / 2.57× | 0.011 | **17.44×** / 257.4× / 4.61× |
| `shear_flow` (2) | 0.00004 | **523.0×** / 2,618× / 10.83× | **83.26×** / 554.3× / 2.24× | 0.0004 | **261.9×** / 19,779× / 45.34× |

*Crucial Audit Finding:* (1) The ordering **`PCA < Native << Orth-Q << Random-K`** holds inside every individual dataset **except TRL at Top-20%** (native 0.89× vs. PCA 0.93×; corrected 2026-12-06); (2) the pre-audit `0.386×` "61% rollout denoising" claim was an artifact of `t0=0` quiescent-start `rayleigh_benard` frames and does **not** replicate on developed midpoint rollouts across 18 trajectories (`1.606×` pooled; `1.243×` on TRL).

### 2.3 Selection-Bias Discovery in Subcircuits & Rule Recovery (`all40` vs. Unbiased `rand20`)
Comparing a mixed `top20 + rand20` native sample against uniformly random orthogonal directions produced **spurious significance** (`all40` Gini $p=0.001$–$0.012$; `all40` AUROC $0.806$ / $0.839$ at $p=0.0024 / 0.0005$). Restricting to the **unbiased `rand20` subset** eliminated every apparent native advantage (Gini $p=0.093$–$0.350$; AUROC $p=0.268$–$0.553$), and median causal recovery was `0.000` across all three depths.

## 3. Layman Summary
Putting all 163,840 neurons of `gphyt-XL` through Goodfire's full cleanliness battery across 18 trajectories from four fluid domains yields a razor-sharp scientific distinction: **the native neuron coordinate system is genuinely privileged over random rotations** (beating random rotations on 18 out of 18 trajectories by `2.6×` on 1-step and `14.3×` on 10-step rollouts, with heavy-tailed firing bursts), **yet continuum physics still lives on a correlated low-rank manifold where PCA beats native sparsity even on 10-step rollouts** (`1.23× vs 1.61×`), and an *average* native neuron has no edge over a random direction in linear/rank physical correlation, regime purity, reader concentration, or concise 2-feature rule recovery (`median = 0.000`).
