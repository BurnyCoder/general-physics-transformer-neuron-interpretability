# Preregistration Addendum (2026-12-06): Independent Audit + Confirmatory H6 Replication

**Date written:** 2026-12-06. This file was committed and pushed to GitHub **before** any new GPU run of this audit and **before** the four replication HDF5 files below were downloaded.
**Author:** Libor "Burny" Burian (Hypercurious Lab). Analysis plan drafted by the audit agent (Claude Code) on the user's instructions.
**Relation to the original preregistration:** [`preregistration.md`](preregistration.md) (2026-12-04) is left **unchanged**. This addendum (i) fixes how each original criterion is evaluated *literally*, (ii) pre-specifies a confirmatory replication of the H6 headline neurons on **fresh, never-loaded trajectories**, and (iii) states which audit analyses are post hoc.

---

## 0. Why an addendum is needed (honest status before any new data)

An independent audit of the 2026-12-05 results (full report: `reports/reviews/independent-audit-2026-12-06.md`) found that:

1. **The H6 criteria actually applied were not the preregistered ones.** C2 used a z-score of $|z|>1.5$ plus a raw permutation $p<0.05$, and Holm only for the parametric t-test. C5 used raw $p<0.05$, although Holm-adjusted values were computed. C4 used $\ge$ rather than $>$. Cohen's $d$ was never computed. The thresholds were loosened after the v1 test results were seen (`git diff 81a0356 b6cbae7`). The literal preregistered C2 ($p_{\text{adj}}<0.001$) and C5 ($p_{\text{adj}}<0.01$) are **unattainable** with $M=100$ and $m=20$–$25$ controls. The smallest Phipson–Smyth p-value is $1/(M+1)$.
2. **The neurons promoted to "high-power" status ($M=100$) were chosen after seeing their $M=30$ test results.** The old held-out test set is therefore no longer a clean test set for these seven neurons.
3. The **H1 / H2b / H3 / H4 / H5 verdicts depend on post-hoc choices.** Examples: the aggregation of the NMSE ratio, a post-hoc "0% axes > 0.8" rule for H2b, and zero-filled recovery scores for H5. Those audit re-analyses are **post hoc**. They use the same data, and the audit saw the old numbers before writing this file. They are labelled `[Audit / Post-Hoc]` everywhere. **Only Section 2 below is confirmatory.**

---

## 1. Literal evaluation rules for the original preregistration (applied to the existing 2026-12-05 results)

These rules are written down to resolve ambiguities in the original text. Where the original text is ambiguous, **every** reasonable reading is reported side by side, and the verdict says which reading it uses.

| Hyp. | Literal preregistered rule (as written 2026-12-04) | How the audit evaluates it |
|---|---|---|
| H1 | Falsified if Top-20% 1-step NMSE > 2.0× intact **or** native does not beat Random-20% ($p_{\text{adj}}\ge 0.01$). Primary metric = per-channel NMSE over active channels (`model_eval.py`). | The ratio is reported under all of these aggregations: (a) pooled ratio-of-means (what the paper reported), (b) median of per-trajectory ratios, (c) geometric mean of per-trajectory ratios, (d) per dataset, (e) in-distribution (RB, SF) only. 95% CIs come from a 10,000-resample dataset-stratified bootstrap. The per-channel primary metric was **not saved** for sparsified conditions in the old run; it is added to the re-run (Section 3). The aggregation was not specified in advance, so the audit treats H1 as *falsified for a population* whenever that population's median per-trajectory ratio exceeds 2.0, and says so explicitly. |
| H2a | Native Top-K strictly lower NMSE than 3 Haar-random $Q$ and PCA at $K\in\{5,10,20\}\%$; falsified vs $Q$ if $p_{\text{adj}}\ge0.01$ or $r<0.3$. | Wilcoxon + Holm across $K$ as preregistered; vs. $Q$ and vs. PCA reported separately. |
| H2b | Rotation recovery higher than random orthogonal matrices, $p<0.001$. | Preregistered rule applied **as written**: compare optimized-rotation Hungarian-matched cosine to the random-orthogonal null. The post-hoc "0% axes > 0.8" rule is reported separately and labelled post hoc. The preregistered dimension $SO(d_{\text{mlp}}{=}5120)$ was replaced by $SO(128)$ on the top-variance neurons; this deviation is logged. |
| H3a/H3b | Native > random orthogonal directions, $p_{\text{adj}}<0.01$. | As preregistered. Deviations logged: Discovery data instead of held-out, the paired test actually used, and the definition of tail purity. |
| H3c | Falsified if Spearman($\log$ params, cleanliness) $\le 0$. | Exact $n{=}4$ Spearman $p$ (one-sided $p$ for $\rho=1$ is $1/24 = 0.0417$) reported next to $\rho$. Per-dataset trends reported. |
| H4 | Falsified ("SAEs win") if $<10\%$ alignment AND non-aligned ablations hurt more AND SAEs have higher steering specificity ($p_{\text{adj}}<0.01$). | Each conjunct is evaluated separately. Exact sign test and Wilcoxon on the 15 layer×observable steering pairs. Both the gradient-selected and the correlation-selected comparisons are reported. H4(ii) (ablation-damage recovery) was not run; this is stated. |
| H5 | Falsified if median AUROC $\le 0.70$ or median recovery $\le 0.15$ or not above random-direction rules ($p_{\text{adj}}\ge0.01$). | Recovery reported **both** with the old zero-fill (damage $\le 10^{-10}\Rightarrow$ recovery $=0$) and restricted to units with positive ablation damage. |
| H6 | ALL FIVE criteria (C1–C5) on held-out test trajectories, with C2 = Holm $p_{\text{adj}}<0.001$ **and** Cohen's $d>1.5$ vs $M{=}30$ random neurons **and** $M{=}30$ random directions; C4 $>60\%$; C5 = ablation shifts $\Phi$ in the predicted direction **or** patching $p_{\text{adj}}<0.01$. | Literal flags are computed from the stored control draws. Each candidate gets two verdict columns: **literal** and **amended (post-hoc, as published 2026-12-05)**. Holm family for the old run = the 21 frozen candidates (as in the original code). |

---

## 2. CONFIRMATORY: H6 replication on fresh trajectories

### 2.1 Data (fresh; never loaded by any earlier run of this project)

Four Well **test-split** files, downloaded only after this addendum is pushed. All are parameter settings inside GPhyT's training distribution: GPhyT trains on the train split of `rayleigh_benard` and `shear_flow`, and these files are test-split trajectories.

| Dataset | File | Expected trajectories |
|---|---|---|
| `rayleigh_benard` | `rayleigh_benard_Rayleigh_1e8_Prandtl_1.hdf5` | 5 |
| `rayleigh_benard` | `rayleigh_benard_Rayleigh_1e9_Prandtl_1.hdf5` | 5 |
| `shear_flow` | `shear_flow_Reynolds_5e4_Schmidt_1e0.hdf5` | 4 |
| `shear_flow` | `shear_flow_Reynolds_1e5_Schmidt_1e0.hdf5` | 4 |

- **All** trajectories in these files are used ($N_{\text{traj}}$ expected 18).
- **One window per trajectory**, at the trajectory midpoint chosen by the existing loader rule `max_windows_per_traj=1`, which gives $t_0 = 98$ for 200-step trajectories. This avoids the quiescent $t_0=0$ start. $n_{\text{in}}=4$, $\Delta t$ stride 1, `stats.yaml` z-score normalisation, identical to the original pipeline.
- The window list is interleaved RB/SF, so every test sees both datasets.
- **Nothing is fitted on these files.** The neuron mean $\bar a_{L,n}$ and std $\sigma_{L,n}$, the control neurons' Discovery means, and the operating point $\alpha=+2\sigma$ are all taken frozen from the original Discovery split and `results/run1_steering_verified_XL.json`.
- **Loader isolation.** The original runs used every HDF5 file in each data folder. A file allow-list in `config.py` must therefore keep the new files out of every original phase (`STUDY_FILES`). It routes them only into the replication phase (`REPLICATION_FILES`). Otherwise the trajectory-disjoint splits of the original study would silently change.

### 2.2 Units (hypotheses) and multiplicity

The seven neurons headlined on 2026-12-05 are tested. Target observables are frozen.

| # | Unit | Target observable |
|---|---|---|
| 1 | L31 N213 | `vel_y` |
| 2 | L31 N445 | `vel_x` |
| 3 | L26 N3317 | `vel_x` |
| 4 | L26 N886 | `vorticity` |
| 5 | L26 N3787 | `vorticity` |
| 6 | L9 N4765 | `temporal_rate` |
| 7 | L9 N1899 | `temporal_rate` |

**Holm family = these 7 units**, separately for each control arm (random neurons, random directions, patching, ablation).

### 2.3 Criteria (evaluated literally)

**C1, dose-response.**
- $\alpha\in\{-3,-2,-1,0,1,2,3\}\sigma$, additive post-GELU steering on all tokens.
- Statistic: Spearman $\rho$ between $\alpha$ and the trajectory-mean target shift.
- Pass if $|\rho|\ge0.85$ and $p<0.01$, where $p$ is **exact**, enumerating all $7!$ permutations.

**C2, controls.** At $\alpha=+2\sigma$. The statistic for a unit is $S=\overline{\Delta\Phi}$, the signed shift averaged over the 18 trajectories (as in the original code).

- **Random-neuron arm: complete enumeration.** Every other neuron of layer $L$ is tested, i.e. **all 5,119**, norm-matched in residual-write norm. The approved plan said $M=7{,}500$, but a layer only has 5,119 other neurons, so complete enumeration is the maximum. It makes the p-value exact rather than Monte Carlo. Two-sided permutation $p=(1+\#\{|S_c|\ge|S|\})/(N+1)$.
  - **Stated in advance:** the smallest attainable value is $1/5{,}120=1.95\times10^{-4}$. The first Holm step needs $7\times p<0.001$, i.e. $p<1.43\times10^{-4}$, so **the random-neuron permutation arm cannot meet the literal $p_{\text{adj}}<0.001$ for the most significant unit in a family of 7**. This is a property of the layer width and the family size. It is reported, not worked around.
- **Random-direction arm.** $M=7{,}500$ Gaussian directions in $\mathbb{R}^{d_{\text{mlp}}}$, norm-matched in residual-write norm. Two-sided Phipson–Smyth permutation $p$, so the smallest attainable $p_{\text{adj}}$ in a family of 7 is $7/7{,}501<0.001$.
- **Wilcoxon arm.** The preregistered text says "permutation/Wilcoxon". For each trajectory $t$, compare $|\Delta\Phi_{T,t}|$ to the per-trajectory 95th percentile of $|\Delta\Phi_{c,t}|$ over that arm's controls. Use an exact one-sided Wilcoxon signed-rank test, $n=18$, whose smallest $p$ is $2^{-18}$. Holm over 7 units.
- **Effect size.** $d=(|S|-\text{mean}_c|S_c|)/\text{sd}_c(|S_c|)$: the target's standardized distance from the control distribution. With a single target unit this is Glass's $\Delta$ (control-group SD), the only well-defined form of "Cohen's $d$" when $n_{\text{target}}=1$.
- **Decision rules.** Pre-specified primary C2 decision (literal):
  $$\text{C2}=\bigwedge_{\text{arm}\in\{\text{neur},\text{dir}\}}\big[(p^{\text{perm}}_{\text{adj}}<0.001\ \lor\ p^{\text{Wilcoxon}}_{\text{adj}}<0.001)\ \land\ d>1.5\big].$$
  Also reported: **C2-strict-perm**, which requires the permutation arm itself to reach $p_{\text{adj}}<0.001$ in both arms. For the random-neuron arm it is unattainable, as stated above.

**C3, specificity and rollout stability.**
- **Specificity.** Target-to-collateral ratio > the 95th percentile of the specificity ratios of all controls of both arms. Each observable shift is normalised by its pixelwise RMS, as in the original code.
- **Rollout.** 10-step autoregressive rollouts at $\alpha\in\{0,+2,-2\}\sigma$ from **all 18** windows. Pass requires all of the following:
  - every value finite;
  - max-abs ratio $\le10$ relative to the unsteered rollout;
  - "bounded energy drift": step-10 kinetic-energy ratio steered/unsteered in $[0.1, 10]$;
  - "bounded divergence drift": step-10 mean $|\nabla\cdot\mathbf u|$ ratio $\le10$.

**C4, locality.**
- Additive steering is applied only on the central $2\times2$ token patch. Measure the fraction of 1-step delta energy over active channels that lies inside the patch plus a 1-patch halo.
- Mean over **all 18** windows. Pass if **strictly $>0.60$**.
- Layer-31 units are flagged `architecturally_trivial`, since the final layer writes straight to the detokenizer. Their pass is reported but not counted as evidence of locality.
- The step-3 propagation fraction is reported descriptively. The preregistration gives no number for it.

**C5, necessity / counterfactual transfer.**
- **Ablation arm.** Clamp the unit to its Discovery mean on the top-50% highest-firing windows (9 of 18). Compute the shift signed by the predicted direction. Compare with $m=1{,}000$ random neurons, each clamped to its own Discovery mean. These are the first 1,000 of the pre-specified random enumeration order. One-sided $p$; Holm over 7.
- **Patching arm.** Within each dataset, pair the 3 highest-$\Phi$ windows (donors) with the 3 lowest-$\Phi$ windows (recipients), giving 6 pairs. Transplant the unit's activation. Compare with $m=1{,}000$ random neurons patched the same way. One-sided $p$; Holm over 7.
- The preregistered text admits two readings of the ablation arm, so both are reported:
  - **C5-directional:** the mean signed ablation shift is $>0$.
  - **C5-significant:** ablation Holm $p_{\text{adj}}<0.01$.
- **Primary literal C5** = C5-directional OR patching $p_{\text{adj}}<0.01$. This follows the preregistered text "shifts $\Phi$ in the predicted opposite direction, OR … patching … $p_{\text{adj}}<0.01$".
- **Strict C5** = C5-significant OR patching $p_{\text{adj}}<0.01$.

**H6 replication verdict.**
- A unit **replicates (literal)** if C1 ∧ C2 ∧ C3 ∧ C4 ∧ C5 (primary literal versions). It **replicates (strict)** if it also passes C2-strict-perm and strict C5.
- H6 is **confirmed on fresh data** if ≥1 unit replicates (literal) with C4 not architecturally trivial. It is **confirmed (trivial-locality caveat)** if the only replicating units are in layer 31.
- **Falsification:** H6 is falsified on fresh data if 0 of the 7 units replicate (literal).
- Each criterion's outcome is reported per unit, whatever the verdict.

### 2.4 Compute rules (fixed in advance)

- **Exact prefix caching.** An intervention at layer $L$ cannot change blocks $0..L-1$. Control forward passes therefore start from the cached residual stream entering block $L$. Equivalence with the full forward pass is asserted on the GPU before the run (max-abs difference logged).
- **Futility stopping (Besag & Clifford, 1991, Biometrika 78:301).** Controls are processed in a pre-specified random order (seed `20261206`). An arm may stop early once at least 1,000 controls are processed **and** $h=10$ exceedances $|S_c|\ge|S|$ have been seen; the arm's p-value is then $h/l$, where $l$ is the number of controls drawn. This only fires when the arm can no longer reach $p_{\text{adj}}<0.001$, so it cannot change any pass decision.
- **No reduction of $M$ or of the window set for time.** If a timing pilot projects more than 10 h, the run simply takes longer.
- **Checkpointing.** Results are flushed per unit and per control chunk (`results/run5_h6_replication/`), so the run can resume after an OS restart. Every control draw, as per-trajectory shifts, is saved so that all p-values can be recomputed independently.

### 2.5 Exploratory (not confirmatory) on the same fresh data

1. **All 21 frozen candidates** re-run on the 18 fresh windows with the existing published (amended) validator at $M=100$. This tests whether the *amended* 2026-12-05 verdicts replicate. Labelled exploratory.
2. **Stronger "screen-pool" null.** The target is compared with the other neurons in the top 1% of the gradient-screening composite score for the same observable and layer, about 50 neurons. Those neurons are re-scored on the original Discovery windows with the original screening code. This asks whether the target is special *among strongly attributed neurons*, not merely among random ones. Labelled exploratory. It is skipped (and said so) if compute runs out.

---

## 3. Post-hoc audit re-runs on the ORIGINAL data (provenance + metric repairs; not confirmatory)

1. **`--phase run1_clean` re-run from committed code.** Several result JSONs contain keys (e.g. `loss_convention`) that no committed code writes, so their provenance is broken. The re-run adds:
   - per-channel NMSE (the preregistered primary metric) and per-window values for every condition;
   - the preregistered $|a|$ ranking alongside the implemented $|a-\bar a|$ ranking;
   - a $t_0=0$ flag on windows;
   - final-step and all-frame 10-step NMSE;
   - a $K=100\%$ identity-rotation control (bf16 round-off floor);
   - PCA from $\ge8{,}192$ Discovery tokens;
   - complement-$K$ Wilcoxon + Holm.
2. **Run 4 small controls.**
   - Impulse test on **all** ID-test RB/SF trajectories × 3 developed $t_0$, with $M=20$ norm-matched random-neuron impulses. For RB, the incompressible impermeable-wall constraint $\int u_y\,dx=0$ at every $y$ is checked.
   - Random-pair additivity null ($M=30$ random pairs) with window-bootstrap CIs.
   - Recovery fine-tune seeds 43 and 44 (3 seeds total).

All outcomes of Sections 2–3 are reported, whatever their direction.
