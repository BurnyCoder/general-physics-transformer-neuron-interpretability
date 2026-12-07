# Executive Summary: Are Physics-Foundation-Model Neurons Already Clean? (GPhyT-XL)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)
**Date:** December 5, 2026; revised after an independent audit on December 6, 2026
**Full paper:** [`reports/paper.pdf`](paper.pdf) | **Independent audit (supersedes the Dec 5 audit):** [`independent-audit-2026-12-06.md`](reviews/independent-audit-2026-12-06.md) | **Audit addendum to the preregistration:** [`preregistration-addendum-2026-12-06.md`](preregistration-addendum-2026-12-06.md) | **Interactive atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) | **HF collection:** [gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

All numbers below come from `results/*.json`; the same values appear as generated macros in the paper (`reports/tables/generated_macros.tex`). "Literal" means the preregistered rule as written; "amended" means the post-hoc rule the first version used.

---

## What was tested

Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) argue that native MLP neurons of large language and vision models are already a largely interpretable, functionally sparse basis. [Rosenfeld & Sonnewald (2026, arXiv:2606.11657)](https://arxiv.org/abs/2606.11657) found distributed, "murky" representations in a continuum-dynamics foundation model. We preregistered six hypotheses (H1–H6) and tested them on **GPhyT-XL** ([Wiesner et al., 2025](https://arxiv.org/abs/2509.13805); 795.81M parameters, 32 dense-GELU layers, 163,840 neurons, `bfloat16`) on 42 held-out Well trajectories from four datasets: `rayleigh_benard` and `shear_flow` (in GPhyT's training mixture), `euler_multi_quadrants_openBC` (a boundary-condition shift of a training dataset, used in Discovery, so not zero-shot) and `turbulent_radiative_layer_2D` (TRL; absent from GPhyT training, but screened in an exploratory pilot before Experiment 1A, so not "100% isolated"). We also used the `S`/`M`/`L` checkpoints and trained 12 BatchTopK SAEs (one global inference threshold, [Bussmann et al., 2024](https://arxiv.org/abs/2412.06410) §3.1; not JumpReLU).

## Verdicts

| Hypothesis | Literal preregistered verdict (audit) | First version (Dec 5) |
| :--- | :--- | :--- |
| H1 functional sparsity | **Falsified in-distribution.** Top-20% median ratio 68.4× on the 6 ID trajectories (all > 2.0×); holds only on TRL (median 0.87×) | Confirmed (pooled 0.970×) |
| H2a privileged basis | **Supported vs. random rotations and random subsets** (18/18, Holm p = 2.67e-5); **not vs. PCA** (native better on 7/18) | Supported vs. Q |
| H2b rotation recovery | **Supported as written, weakly** (cos 0.2525–0.2810 vs. null 0.2402, p = 1/1001; SO(128) instead of SO(5120)) | Falsified (post-hoc rule) |
| H3a census selectivity | **Falsified** (native < random on Pearson and Spearman) | Falsified |
| H3b subcircuits | **Falsified** on the unbiased `rand20` subset (reader Gini p = 0.093–0.350) | Falsified |
| H3c scale trend | **Positive, n = 4** (ρ = +1, exact one-sided p = 0.0417; not monotone within RB or SF) | Confirmed (no p-value) |
| H4 SAE vs. native | **Inconclusive** (SAEs badly undertrained; gradient-selected 10/15 natives, correlation-selected 7/15) | Natives win |
| H5 rules and recovery | **Falsified** (unbiased AUROC not above random rules, p = 0.27–0.55; recovery score uninterpretable) | Partially falsified |
| H6 single-neuron steering | **0/21 pass** in the original run (C2 unattainable with M ≤ 100); on fresh data **2/7 replicate, both in layer 31** (confirmed only with the trivial-locality caveat) | Confirmed (3 + 2 "broadcast", amended) |

---

## What holds

1. **Native basis vs. random bases (H2a, partly).** Native Top-10% pooled 1-step NMSE ratio **1.348×** vs. Orth-$Q$ 3.546× and Random-10% 31.97×; native beats Orth-$Q$ on **18/18** trajectories at $K = 5, 10, 20\%$ ($p_{\text{adj}} = 2.67\times 10^{-5}$). On developed-midpoint 10-step rollouts, Top-20% native gives a pooled **1.606×** vs. Orth-$Q$ 22.92×.
2. **Scale trend (H3c), four points.** Top-10% pooled ratio **3.439× → 2.203× → 1.690× → 1.335×** (`S` → `XL`), Spearman $\rho = +1$, exact one-sided $p = 1/24$; the $Q$/native gap narrows 7.31× → 2.56×. `S` ran in `float32`, the others in `bfloat16`. Mean peak Spearman selectivity also rises (0.447 → 0.468), but random orthogonal directions rise as much and stay higher (post hoc), so that part of the trend is not native-specific.
3. **Large steering effects relative to random neurons (descriptive, amended criteria).** 19/21 frozen candidates have $|\rho| = 1.00$ dose-response. Headline units: `L31 N213 → vel_y` ($z_{\text{rn}} = +21.77$, $p_{\text{perm}} = 0.0099$, step-3 locality 36.9%, OOD $z = +5.61$); `L31 N445 → vel_x` ($z_{\text{rn}} = +13.75$, OOD $z = +14.58$); `L26 N3317 → vel_x` ($z_{\text{rn}} = -13.01$, 1-step locality 60.0%, step-3 28.7%, signed ablation $z = +26.5$, OOD $z = -8.95$); `L26 N886` / `L26 N3787 → vorticity` ($z_{\text{rn}} = -14.62$ / $+9.96$, locality 51.2% / 36.1%, OOD $z = -5.11$ / $+11.97$, Shapiro–Wilk $p = 0.39$–$0.48$); `L9 N4765` / `L9 N1899 → temporal_rate` ($z_{\text{rn}} = +13.88$ / $+12.94$, OOD $z = +7.28$ / $+6.35$, Shapiro–Wilk $p = 0.84$–$0.97$). The control set is unselected random neurons (a weak null), and $p_{\text{perm}} = 0.0099 = 1/101$ is the floor for 100 controls.
4. **Descriptive Run-4 results (first reported without controls; post-hoc controls in the README table).** Pair additivity 0.995 (vorticity pair) and 0.945 (clock pair). A single impulse on `L31 N213` retains 58.2% at the Rayleigh–Bénard walls and 117.0% in periodic shear flow (vs. a sustained push of +0.0764). Clamping the negative GELU trough to 0 costs 1.181× vs. 90.77× for the positive tail. A 120-step `GPhyT-S` Top-10% recovery fine-tune cuts the 10-step rollout ratio **15.5×** (102.14× → 6.57×; dense trade-off 2.36×). Post-hoc controls (audit): the impulse retention is typical of 20 residual-norm-matched random-neuron impulses (45th / 60th percentile), the Rayleigh–Bénard mean-u_y offset that the walls forbid is still 0.007 true-u_y RMS after 10 steps (unsteered 0.001), the pair-additivity nulls (30 random same-layer pairs) are 60–67× weaker in effect and so cannot show the pairs are special, and the fine-tune gives a 10-step ratio of 6.31 ± 0.31 over seeds 42/43/44 (`results/audit_controls_XL.json`, `results/run4_recovery_finetune_S*.json`).

## What fails

1. **H1 in-distribution.** The pooled Top-20% ratio (0.970×) is dominated by TRL, which supplies 97.5% of the denominator. Per trajectory: median 1.56× [1.54, 2.69], geometric mean 3.79× [2.71, 5.35], ID median 68.4×. Per dataset (pooled): RB 5.43×, SF 83.26×, Euler 3.42×, TRL 0.89×. At Top-10%: RB 20.0×, SF 523×, Euler 8.87×, TRL 1.06×.
2. **H2a vs. PCA.** Discovery PCA reaches 0.995× (1-step Top-10%) and 1.225× (10-step Top-20%; 1.444× vs. native 11.10× at Top-10%). Native also loses to Complement at $K \le 5\%$.
3. **H3a.** Native loses to random directions on Pearson (0.397 vs. 0.419) and preregistered Spearman (0.426 vs. 0.436); tail purity $p \ge 0.86$. Only excess kurtosis is higher.
4. **H3b and H5.** On the unbiased `rand20` subset, reader Gini ($p = 0.093$–$0.350$) and rule AUROC ($p = 0.268$–$0.553$) are null. Median AUROC exceeds 0.70 only when top-correlated units are included. The "0.000 median recovery" in the first version was a zero-fill artifact; on units with measurable damage the median is 1.50 (L6, n = 5, all at the clip ceiling), 0.53 (L16), 0.61 (L27).
5. **H6 under the literal rules.** 0/21. The minimum attainable Holm $p$ for C2 was 21/101 = 0.208. For `L31 N213`, `L31 N445` and `L26 N3317`, C2 is the only literal failure, so the original run is uninformative about them.
6. **H6 on fresh data (confirmatory).** On 18 fresh trajectories (all 5,119 other neurons of the layer and 7,500 random directions as controls per unit), all 7 headline units pass C1–C3: Glass's Δ is 7.4–22.6 against the random-neuron null. Every unit outside layer 31 fails locality (C4 > 60%): `L26 N3317` 0.559, `L26 N886` 0.442, `L26 N3787` 0.353, `L9` units 0.12. Only `L31 N213` and `L31 N445` replicate (literal), and their locality (1.000) is architecturally trivial. 0/7 replicate under the strict reading. Patching reaches Holm p_adj < 0.01 for no unit. `L31 N213`'s random-neuron arm stopped early (futility rule) after 2,750 controls, so its C2 pass rests on the Wilcoxon reading computed from those controls. The amended validator passes 2/21 on fresh data (plus 3 "broadcast"). Details: [review §14](reviews/independent-audit-2026-12-06.md), [`run5_h6_replication/experiment.md`](experiments/run5_h6_replication/experiment.md).

## What was over-claimed in the first version

- **H6 "confirmed".** Used C2/C4/C5 thresholds loosened after the first test results (`git diff 81a0356 b6cbae7`); an unlogged "C5 refresh" ($m$: 15 → 25) flipped `L26 N3317` to a pass, and its counterfactual patch goes the wrong way ($z = -137$). The "broadcast" category drops C4.
- **"Natives beat SAEs on steering" (10/15, `L27` 4/5, 2.58× mean specificity 3.86 vs. 1.50).** The omitted correlation-selected comparison gives natives 7/15 with a higher SAE mean (0.52 vs. 0.25); sign-test $p = 0.151$ for the gradient-selected comparison. The SAEs saw 32,768 tokens; 92.7–97.1% of latents are dead.
- **"SAEs beat sparsity-matched natives +39% / +94% / +46%".** The density match used the all-latent density, so natives were 14–35× sparser than live SAE latents; FVU (0.0765–0.1144) is total-variance FVU, not per-feature. 0.0% of live atoms are near-copies of a neuron (mean max $|\cos|$ = 0.109–0.114).
- **"Boundary-condition momentum physics".** Incompressibility with impermeable walls forces $\int u_y\,dx = 0$ at every height, so 58% retention is partial enforcement; in shear flow the channel is the streamwise velocity, whose domain mean the unforced periodic equations conserve exactly, so 117% overshoots the exact 100%; n = 1 trajectory per dataset, no control.
- **"Held-out" shear flow.** The shear-flow files (study and replication) are from The Well's Hugging Face v1.0 copy, whose [card](https://huggingface.co/datasets/polymathic-ai/shear_flow) says about 80% of test trajectories are exact copies of training trajectories. GPhyT trained on `shear_flow`, so intact SF errors may be optimistic and the SF sparsity ratios inflated. Our own splits contain no duplicate trajectory (`results/data_integrity.json`).
- **L1 Lasso probes** (R² = 0.79–0.83 for `vel_x`, `vel_y`, vorticity in `L16` with 44–64 neurons; single-neuron vorticity 0.150) use 3 training and 3 test trajectories, a fixed α and no control task, so they are descriptive.

## Candidate synthesis (post hoc, untested)

The first version proposed "distributed readout vs. sparse native causal actuation". It is kept only as a hypothesis: the PCA result, the 0/21 literal H6 verdict, the weak steering null and the correlation-selected SAE comparison all count against it. A test would compare selected native neurons with selected non-native directions (PCA components, decoder directions of a properly trained SAE) chosen by the same screen on held-out data.
