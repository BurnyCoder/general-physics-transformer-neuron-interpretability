# Are Physics-Foundation-Model Neurons Already Clean? A Preregistered Audit of Native-Neuron Sparsity, Basis Privilege, and Single-Neuron Steering in the General Physics Transformer (GPhyT)

> **Status (2026-12-07): study complete, re-evaluated by an independent audit (2026-12-06); the confirmatory H6 replication on fresh trajectories is complete: 2/7 headline neurons replicate, both in the final layer, where locality is trivial.** The audit found that several published verdicts depended on choices made after the results were seen. This README reports each hypothesis twice: the **literal preregistered verdict** and the **amended (post-hoc) verdict** the first version published.
> 📄 [**Paper (`reports/paper.pdf`)**](reports/paper.pdf) · 📋 [**Executive Summary**](reports/summary.md) · 🔬 [**Independent Audit (2026-12-06)**](reports/reviews/independent-audit-2026-12-06.md) · 📝 [**Preregistration**](reports/preregistration.md) + [**Audit Addendum**](reports/preregistration-addendum-2026-12-06.md) · 📖 [**Jargon Glossary (Layman & Expert)**](docs/glossary.md) · 🌐 [**Interactive Neuron Atlas & Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) · 🤗 [**Hugging Face Collection (12 SAEs + Atlas Dataset)**](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

**Question.** Goodfire's essays *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) argue that the native MLP neurons of large language and vision models are already a largely interpretable, functionally sparse basis. An interpretability study of a continuum-dynamics foundation model found distributed, "murky" representations instead ([Rosenfeld & Sonnewald, 2026, arXiv:2606.11657](https://arxiv.org/abs/2606.11657)). We ask which picture describes a dense-GELU **physics foundation model**: the **General Physics Transformer** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805); [code](https://github.com/FloWsnr/General-Physics-Transformer); [checkpoints](https://huggingface.co/flwi/Physics-Foundation-Model)).

**What we did.** Six hypotheses (H1–H6) were [preregistered](reports/preregistration.md) and tested on the largest checkpoint that fits an 8 GB laptop GPU, **`GPhyT-XL`** (795.81M parameters, 32 dense-GELU layers, 163,840 MLP neurons, `bfloat16`), plus `S`/`M`/`L` for a 4-point scale trend. Data: 42 trajectory-disjoint held-out simulations from four datasets of *The Well* ([Ohana et al., 2024, arXiv:2412.00568](https://arxiv.org/abs/2412.00568)): `rayleigh_benard` and `shear_flow` (in GPhyT's training mixture), `euler_multi_quadrants_openBC` (a boundary-condition shift of the periodic Euler training set) and `turbulent_radiative_layer_2D` (TRL; absent from GPhyT training). Methods: mean-ablation sparsity against random rotations, random subsets and PCA; Lie-exponential rotation recovery; a 163,840-neuron selectivity census; linearized-LayerNorm subcircuits; 12 BatchTopK sparse autoencoders ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)); L1 sparse probes; and single-neuron causal steering against norm-matched random controls.

**What we found, read literally.** Mostly negative. Native neurons are privileged relative to **random** rotations and random subsets, but not relative to PCA. Keeping the top 20% of native activations does **not** preserve in-distribution accuracy. Selectivity, subcircuit and rule-recovery metrics are no better than random directions. Under the preregistered statistics, **0 of 21** steering candidates pass H6 in the original run (the preregistered C2 threshold was unattainable with the controls drawn). On 18 fresh trajectories, with all 5,119 other neurons of the layer as controls, all 7 headline neurons are strong, monotone, specific actuators of their observables, but only the 2 final-layer neurons are also **local**, so H6 is confirmed only with the pre-specified trivial-locality caveat. The first version's thesis, *"distributed readout vs. sparse native causal actuation"*, is kept only as a **post-hoc hypothesis** with the counter-evidence beside it ([paper §5](reports/paper.pdf)).

---

## Whole-Paper Overview (X / Twitter Infographic)

![Whole-Paper Overview of GPhyT-XL Native Neuron Interpretability and Causal Steering](reports/figures/twitter_overview.png)

---

## Architecture & Experimental Methodology

![GPhyT-XL Native GELU Hook Architecture and 3-Pillar Interpretability Pipeline](reports/figures/fig0_architecture.png)

### How It Works — Plain-Language (Layman) vs. Expert Explanation

- **In layman's terms.** GPhyT is a 796-million-parameter AI trained on simulation movies of fluids and heat flow. Give it 4 frames of swirling plumes or shear flows and it predicts the next frame, without being given the equations. Much interpretability work assumes a network's own neurons are an unreadable tangle and trains a separate "translator" (a sparse autoencoder) to decode them. Goodfire recently argued that, in big language models, the neurons may already be readable. We checked this for GPhyT, writing down in advance what would count as success. The honest answer is "mostly no": switching off 80% of the neurons hurts predictions badly on the kinds of flows GPhyT was trained on; the built-in neurons beat randomly mixed neurons but not a standard compression method (PCA); and single neurons that seemed to act like "control dials" (pushing a jet sideways, spinning up a vortex, speeding up the simulation clock) did not pass the strict statistical bar we had set. They do move the flow far more than random neurons pushed equally hard, and we are re-testing the seven best ones on simulations the study had never touched.
- **In expert terms.**
  1. **Preregistered native-basis benchmark on a multi-physics PDE transformer.** Tests Goodfire's native-neuron claims on a 796M dense-GELU transformer across 18 held-out test trajectories (sparsity) and 42 trajectories overall, against **Complement**, **Random-K**, **3× Haar-random orthogonal $Q \in O(d_{\text{mlp}})$** ([Mezzadri, 2007](https://arxiv.org/abs/math-ph/0609050)), **Discovery PCA**, **Lie-exponential $SO(128)$ kurtosis rotation** (`n_null=1000`), **12 BatchTopK SAEs** (one global inference threshold, [Bussmann et al., 2024](https://arxiv.org/abs/2412.06410) §3.1) and **L1 sparse probes** ([Gurnee et al., 2023](https://arxiv.org/abs/2305.01610)).
  2. **Linearized-LayerNorm direct-write attribution for Pre-LN GELU blocks.** $P = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$ centering, exact direct residual-stream write decomposition (`<1e-5` in `float32`), post-GELU chain-rule Jacobian $W_{\text{up}}^\top(\mathrm{GELU}'(z)\odot q)$ for random-direction controls. The first-order Taylor reconstruction error reaches 0.078 at `bfloat16` (audit check).
  3. **Field-space readout.** Projects $W_{\text{down}}[:, n]$ through GPhyT's patchwise `LinearDetokenizer` into $16\times 16\times 5$ stamps and scores neurons against 25 model-coordinate observables (vorticity, enstrophy, divergence, $Q$-criterion [Hunt et al., 1988](https://ntrs.nasa.gov/citations/19890015184), shock index, buoyancy flux, temporal rate).
  4. **Independent audit + confirmatory replication.** The audit re-evaluates every verdict against the literal preregistered rule ([`audit_reanalysis.py`](src/gphyt_interp/audit_reanalysis.py)), logs 19 deviations ([paper App. B](reports/paper.pdf)), and runs a confirmatory H6 replication on 18 fresh trajectories with 5,119 random neurons (complete enumeration of the layer) and 7,500 random directions per unit, Holm-corrected over the 7 headline units ([addendum](reports/preregistration-addendum-2026-12-06.md), [`h6_replication.py`](src/gphyt_interp/h6_replication.py)).

### Key Jargon at a Glance (Layman vs. Expert) — [Full Glossary (`docs/glossary.md`)](docs/glossary.md)

Every term on the [Interactive GitHub Pages Lab](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/#glossary-panel) also has a hover/tap Layman & Expert tooltip.

| Term | Layman (Plain English) | Expert Definition |
| :--- | :--- | :--- |
| **Native MLP Neuron (`GELU`)** | One built-in processing unit inside a layer of GPhyT (5,120 per layer × 32 layers = 163,840 total). | Scalar coordinate $n$ of the post-GELU state $a=\mathrm{GELU}(W_{\text{up}}\,\mathrm{LN}(h)+b_{\text{up}})$. |
| **Literal vs. amended verdict** | "Literal" applies the rule we wrote down before seeing results; "amended" is the looser rule the first version used after seeing them. | Literal = preregistered criterion as written (ambiguities resolved in the [addendum](reports/preregistration-addendum-2026-12-06.md)); amended = post-hoc thresholds, labelled as such. |
| **Steering Scalar $\alpha$ ($\sigma$ units)** | How far you turn a neuron's dial up (`+`) or down (`-`) relative to its normal swing; `±2σ` = test nudge, `±8σ` = strong visual demo. | Additive post-GELU intervention $a'_{L,n}=a_{L,n}+\alpha\sigma_{L,n}$, which is exactly a fixed residual write $\alpha\sigma_{L,n}W_{\text{down}}[:,n]$. |
| **Vorticity ($\omega$) / `vel_x, vel_y`** | `vel_x` = left/right speed; `vel_y` = up/down speed; **vorticity** = how fast a tiny pinwheel would spin. | Normalized channels $u_x$, $u_y$, and 2D curl $\omega=\partial_x u_y-\partial_y u_x$. |
| **`temporal_rate` ($\Delta t$)** | How much the picture changes between frames, like playback speed. | Pixelwise RMS increment $\|\mathbf{X}_t-\mathbf{X}_{t-1}\|_{\text{RMS}}$ over all 5 channels. |
| **Norm-Matched Random Control ($z_{\text{rn}}, p_{\text{perm}}$)** | Placebo test: push random neurons with the same strength. With 100 controls, the smallest possible p-value is 1/101 ≈ 0.0099. | Null shifts matching $\|\delta_c W_{\text{down}}[:,c]\|_2$; Phipson–Smyth $p=(1+\#\{|c_i|\ge|t|\})/(M+1)$ ([Phipson & Smyth, 2010](https://doi.org/10.2202/1544-6115.1585)). A Holm $p_{\text{adj}}<0.001$ over 21 units needs $M \ge 21{,}000$. |
| **Patch Locality (`2×2` / `4×4` Halo)** | Nudge only a small tile of the tank and measure what share of the change stays nearby. | Fraction of active-channel $\|\Delta y\|^2$ inside the $4\times 4$ halo (12.5% of the area). At `L31` the 1-step value is 100% by construction (patchwise detokenizer). |
| **OOD dataset (`TRL`)** | A simulation type GPhyT never trained on. | `turbulent_radiative_layer_2D` is absent from GPhyT's training list; it was excluded from Discovery/Validation/PCA/SAE training but was screened in an exploratory pilot before Experiment 1A, so it is not "100% isolated". |
| **Top-$K$ Sparsity, Orth-$Q$, & PCA** | Keep only the strongest $K\%$ of neurons and compare with doing the same after a random rotation ($Q$) or after a data-aligned compression (PCA). | Per-token Top-$K$ mean-ablation (ranked by $\|a-\bar a\|$) vs. Haar $Q\in O(d_{\text{mlp}})$ and the Discovery covariance eigenbasis, scored by NMSE ratio to intact. |
| **BatchTopK SAE & Lasso Probe** | **SAE**: a separate 4×-wider translator network unpacking neurons into sparse "atoms". **Lasso probe**: a linear team of neurons reading out a field ($R^2$). | 20,480-latent BatchTopK (`k=32`) with one global inference threshold ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410) §3.1; not JumpReLU), trained on only 32,768 tokens; FVU is total-variance FVU. L1 probes as in [Gurnee et al., 2023](https://arxiv.org/abs/2305.01610). |

> Need another term (`NMSE`, `Holm p_adj`, `Glass's Δ`, `Besag–Clifford`, `Shapiro p`, `Kurtosis`, `Leiden`, `Q-criterion`, …)? See the auto-generated [**Layman & Expert Glossary (`docs/glossary.md`)**](docs/glossary.md).

---

## Verdict Scoreboard: Literal Preregistration vs. As Published

Generated by `scripts/generate_artifacts.py` from [`results/audit_reanalysis_XL.json`](results/audit_reanalysis_XL.json) (post-hoc re-analysis of already-seen data) and, once it exists, `results/run5_h6_replication_XL.json` (confirmatory). The same rows are Table 7 of the paper.

<!-- BEGIN GENERATED:scoreboard -->
| Hypothesis | Preregistered rule | Literal verdict (audit) | As published 2026-12-05 | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| H1 functional sparsity | Top-20% 1-step NMSE ≤ 2.0× intact and native beats Random-20% | Falsified in-distribution (median 68.4×, 6/6 ID trajs > 2×); holds only on OOD TRL (median 0.87×); aggregation-dependent overall | Confirmed (pooled 0.970×; TRL = 97.5% of denominator) | Causal ablation (mean-ablation) |
| H2a privileged basis | Native < 3 Haar Q and < PCA at K ∈ {5,10,20}% | Supported vs Q and Random-K; not vs PCA (native better on 7/18 trajs at K=20%) | Supported vs Q; PCA discussed | Causal ablation |
| H2b rotation recovery | Optimized rotation recovers native basis better than random orthogonal, p < 0.001 | Supported as written (cos 0.252–0.281 vs null 0.240, p = 9.99e-04); deviations: SO(128) not SO(5120), weak null | Falsified (post-hoc '0% axes > 0.8' rule) | Optimization vs random null |
| H3c cross-scale | Spearman(log params, cleanliness) > 0 | Weakly supported: ρ = +1 (n = 4, exact one-sided p = 0.0417) for Top-10% tolerance and for mean peak Spearman selectivity (ρ = +1); random directions show the same selectivity trend (ρ = +1, post hoc); not monotone within RB/SF | Confirmed (no p-value) | Correlation across 4 models |
| H4 SAE vs native | SAEs win if <10% aligned AND ablations hurt more AND higher steering specificity (p_adj < 0.01) | Not met. Gradient-selected: native wins 10/15 (sign p = 0.15); correlation-selected: 7/15 (SAE higher mean); SAEs badly undertrained; H4(ii) not run | Natives win (gradient-selected only) | Steering + ablation |
| H5 rules/recovery | Median AUROC > 0.70 and median recovery > 0.15, above random rules (p_adj < 0.01) | Not met. Median AUROC > 0.70 on all 40 units (L6/L16/L27: 0.72/0.82/0.90), but these include top-correlated units; on the unbiased rand20 subset 0.67/0.70/0.80 vs random 0.64/0.70/0.75 (MWU p = 0.27–0.55); recovery not interpretable (ablation damage ≈ noise; zero-filled median 0) | Partially falsified (median recovery 0.000) | Prediction + ablation |
| H6 single-neuron steering | All of C1–C5 incl. C2 Holm p_adj < 0.001 & Cohen's d > 1.5, C4 > 60%, C5 p_adj < 0.01 | 0/21 pass (C2 unattainable with M = 30–100); fresh-data replication: confirmed only with the trivial-locality caveat, for layer-31 units only (2/7 literal) | Confirmed (3 pass + 2 'broadcast', amended post hoc) | Steering vs random controls |
<!-- END GENERATED:scoreboard -->

### Confirmatory H6 Replication on Fresh Trajectories (the only confirmatory test in the audit)

Seven headline neurons, 18 trajectories never loaded by any earlier run (`rayleigh_benard` Ra = 1e8 / 1e9, `shear_flow` Re = 5e4 / 1e5), all five criteria evaluated as preregistered, Holm over 7 units ([addendum §2](reports/preregistration-addendum-2026-12-06.md)). Figure: [`fig8_h6_replication.png`](reports/figures/fig8_h6_replication.png).

<!-- BEGIN GENERATED:replication -->
| Unit | Target | S (18 trajs) | p_perm neurons (exc/N) | p_perm dirs | Holm p Wilcoxon (neur) | Glass Δ | C1 | C2 | C3 | C4 loc | C5 | Literal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| L31 N213 | `vel_y` | +0.01071 | 0.004 (10/2750) | 1.33e-04 | 2.67e-05 | 7.4 | ✓ | ✓ | ✓ | 1.000 | ✓ | PASS |
| L31 N445 | `vel_x` | +0.002665 | 0.002 (9/5119) | 1.33e-04 | 2.67e-05 | 9.6 | ✓ | ✓ | ✓ | 1.000 | ✓ | PASS |
| L26 N3317 | `vel_x` | -0.00293 | 1.95e-04 (0/5119) | 1.33e-04 | 2.67e-05 | 13.4 | ✓ | ✓ | ✓ | 0.559 | ✓ | fail |
| L26 N886 | `vorticity` | -0.0001045 | 3.91e-04 (1/5119) | 1.33e-04 | 2.67e-05 | 16.0 | ✓ | ✓ | ✓ | 0.442 | ✗ | fail |
| L26 N3787 | `vorticity` | +6.86e-05 | 0.001 (6/5119) | 1.33e-04 | 2.67e-05 | 11.6 | ✓ | ✓ | ✓ | 0.353 | ✗ | fail |
| L9 N4765 | `temporal_rate` | +0.0009908 | 3.91e-04 (1/5119) | 1.33e-04 | 1.07e-04 | 22.2 | ✓ | ✓ | ✓ | 0.119 | ✓ | fail |
| L9 N1899 | `temporal_rate` | +0.001268 | 1.95e-04 (0/5119) | 1.33e-04 | 1.07e-04 | 22.6 | ✓ | ✓ | ✓ | 0.122 | ✓ | fail |

Family verdict: **confirmed only with the trivial-locality caveat, for layer-31 units only** (2/7 units replicate under the literal rules, 0 under the strict rules).
<!-- END GENERATED:replication -->

What the replication shows (causal steering, 7 selected units, fresh data):
- **The effects replicate.** All 7 units pass dose-response (C1), controls (C2) and specificity + rollout stability (C3). Glass's Δ against the complete random-neuron null is 7.4–22.6 standard deviations.
- **Locality does not.** Every unit outside layer 31 fails C4 (patch locality > 60%): `L26 N3317` 0.559 (0.6002 on the old test set), `L26 N886` 0.442, `L26 N3787` 0.353, `L9` units 0.12. The layer-31 units are local (1.000) because the final block writes straight to the detokenizer, which the addendum classified as trivial in advance.
- **Counterfactual patching fails for all 7 units** (smallest Holm p_adj 0.014). The two vorticity units' ablations move vorticity the wrong way.
- **One deviation found during the run.** `L31 N213`'s random-neuron arm hit the futility stop after 2,750 of 5,119 controls (10 layer-31 neurons shift `vel_y` at least as much). Its C2 pass therefore rests on the Wilcoxon reading computed from those 2,750 controls, not on complete enumeration. The addendum's claim that the stop "cannot change any pass decision" holds only for the permutation reading.
- **Exploratory:** the amended (post-hoc) validator passes 2/21 on fresh data (the two layer-31 units) plus 3 "broadcast", against 3 + 2 on the original test set. The planned "screen-pool" null was not run.

### Post-hoc Run-4 Controls (audit, not preregistered)

Run 4's impulse, pair-additivity and fine-tuning results were first reported without controls. `--phase audit_controls` and fine-tuning seeds 43/44 add them ([addendum §3](reports/preregistration-addendum-2026-12-06.md); figure [`fig9_audit_controls.png`](reports/figures/fig9_audit_controls.png)).

<!-- BEGIN GENERATED:controls -->
| Control (post hoc) | Target | Null | Effect-size match | Reading |
| :--- | :--- | :--- | :--- | :--- |
| Impulse retention, RB (12 windows / 4 trajs) | 0.60 (95% CI 0.57–0.63) | 20 norm-matched random neurons: median 0.66; target at 45th pct | target step-1 shift 46× larger | not neuron-specific |
| Impulse retention, SF (6 windows / 2 trajs) | 1.17 (too few trajs for a CI) | median 1.08; target at 60th pct | 44× larger | not neuron-specific |
| RB mean-u_y offset (true value 0) | step 1: 0.011, step 10: 0.007 | unsteered step 10: 0.001 | — | wall constraint not enforced within 10 steps |
| Pair additivity, L9 clock pair | 0.945 (95% CI 0.879–0.997) | 30 random same-layer pairs: median 0.249 | target \|Δa\|+\|Δb\| 67× larger | near-additive, slightly sub-additive; null cannot show it is special |
| Pair additivity, L26 vorticity pair | 0.995 (95% CI 0.974–1.013) | median 0.635 | 60× larger | additive; null cannot show it is special |
| Top-10% recovery fine-tune (`GPhyT-S`), seeds 42, 43, 44 | 10-step ratio 6.310 ± 0.311 (mean ± SD) | before fine-tuning: 102.137 | — | robust to the fine-tuning seed |
<!-- END GENERATED:controls -->

### Clean Re-run of Run 1 from Committed Code (audit; descriptive)

The original Run-1 result files contain a key (`loss_convention`) that no committed code writes. `--phase run1_clean --results-subdir run1_clean_rerun` re-ran Run 1 from committed code with the audit's metric fixes, and `--phase run1_consistency` compared the two ([`results/run1_clean_rerun/consistency_XL.json`](results/run1_clean_rerun/consistency_XL.json)). No threshold was set in advance.

<!-- BEGIN GENERATED:clean_rerun -->
- **Provenance: the stored numbers reproduce exactly.** Same trajectory sets as the stored run: yes; intact NMSE +0.00%; every non-PCA sparsity ratio within 0.00% (1-step) and 0.00% (10-step); rotation, census, subcircuit and rule-recovery files within 0.00%, 0.00%, 0.00% and 0.00% over every shared number; census arrays byte-identical. Only PCA and the weak-band thresholds change, by design (fitted on 8,192 instead of 2,048 Discovery tokens).
- **H1 on the preregistered per-channel NMSE (Top-20%, 1-step), developed windows (t0 > 0):** pooled 2.693×, median 2.42× (95% CI 2.39–2.51), in-distribution median 76.55× with 6/6 ID trajectories above the 2.0× bound (smallest 4.00×), TRL median 0.92×. With all windows the ID median is 239.77×, inflated by quiescent t0 = 0 windows. **H1 stays falsified in-distribution on the preregistered metric.**
- **Preregistered |a| ranking** makes sparsification worse: Top-20% 1-step pooled field ratio 1.914× vs. 0.970× with |a − ā|.
- **Full-rank PCA:** native beats it on 0/18 trajectories at K = 10% and 6/18 at K = 20%, so the PCA counter-evidence is stronger.
- **10-step reference metric (final step):** Top-10% native 22.249×, Orth-Q 83.014×, PCA 1.323×.
- **Rotation round-trip floor (K = 100%):** identity 1.0004 / Haar Q 1.0000 (1-step), 1.0012 / 1.0001 (10-step); single trajectories up to 1.9% (1-step) and 11.6% (10-step). bf16 round-off does not explain native's advantage over random rotations.
<!-- END GENERATED:clean_rerun -->

The audit also found a bug in its own first version of the round-trip floor: the rotated-basis hook returned its input unchanged at K = 100%, so that floor was exactly 1 by construction. It now really rotates (`force_roundtrip`, tested in `tests/test_hooks.py`), and the floor is measured in its own resumable stage (R1.6, `run1_floor_XL.json`).

### Post-hoc Run-4 controls: how to read them

Both random nulls are matched in residual-stream norm, not in effect size. The random units move the observable far less (effect-size column), so their normalised ratios are much noisier, and the target's percentile within them does not show specificity. "Impulse retention" means the step-10 shift divided by the step-1 shift.

---

## Highlights: What Holds, What Fails, What Was Over-Claimed

### What holds under the literal preregistration
- **Basis privilege vs. random bases (H2a, partly).** Native Top-$K$ beats 3 Haar-random rotations and Random-$K$ on **18/18** test trajectories at $K = 5, 10, 20\%$ (Holm $p_{\text{adj}} = 2.67\times 10^{-5}$). Pooled 1-step NMSE ratios at Top-10%: native **1.348×**, Orth-$Q$ 3.546×, Random-10% 31.97×.
- **Rotation recovery (H2b), as written.** Kurtosis-optimized $SO(128)$ rotations land closer to the native axes than random rotations do (Hungarian cosine 0.2525–0.2810 vs. a null of 0.2402, sd 0.0025; $p = 1/1001$; Holm over 3 layers 0.003). The absolute recovery is small (no optimized axis has $|\cos| > 0.8$), and the test used $SO(128)$ on the top-variance neurons instead of the preregistered $SO(5120)$.
- **Scale trend (H3c), weakly.** Top-10% pooled ratio falls **3.439× → 2.203× → 1.690× → 1.335×** from `S` to `XL` (Spearman $\rho = +1$, $n = 4$, exact one-sided $p = 1/24 = 0.0417$). Within datasets the trend is not monotone (RB $\rho = +0.4$, SF $\rho = +0.2$), and `S` ran in `float32` while the others ran in `bfloat16`. Mean peak Spearman selectivity also rises (0.447 → 0.468), but so does that of random orthogonal directions (0.474 → 0.484, higher at every scale; post-hoc control), so the selectivity trend is not native-specific.
- **Steering effects are large relative to random neurons (descriptive).** Seven native neurons move their target observable 2.96–5.89× more than the largest of 100 norm-matched random neurons (e.g. `L31 N213 → vel_y`, $z_{\text{rn}} = +21.77$; `L26 N886 → vorticity`, $z_{\text{rn}} = -14.62$; `L9 N4765 → temporal_rate`, $z_{\text{rn}} = +13.88$), and keep the same sign on the OOD dataset. The control set is unselected random neurons, a weak null: additive steering adds a fixed decoder vector, so any neuron whose $W_{\text{down}}$ column aligns with the observable will score well.

### What fails under the literal preregistration
- **Functional sparsity (H1): falsified in-distribution.** Keeping the Top-20% native activations gives a pooled ratio of **0.970×**, but TRL supplies **97.5%** of the pooled denominator. Per trajectory, the median ratio is **1.56×** [95% CI 1.54, 2.69]; on the 6 in-distribution trajectories it is **68.4×**, and all 6 exceed the preregistered 2.0× bound (min 4.42×). Only TRL stays below it (median 0.87×). See Figure 7. The verdict also holds on the preregistered per-channel metric (clean re-run section above).
- **Basis privilege vs. PCA (H2a).** Native Top-20% beats Discovery PCA on only **7/18** trajectories ($p = 0.617$). Native also loses to Complement (removing the top units) at $K \le 5\%$ (0/18 wins at $K = 1\%$ and $2\%$, 7/18 at $5\%$).
- **Census selectivity (H3a).** Native neurons are less selective than random directions on Pearson (0.3974 vs. 0.4190) and the preregistered Spearman (0.4264 vs. 0.4356); only excess kurtosis is higher. The census ran on Discovery windows, and "tail purity" measures dataset-regime purity, not physical purity.
- **Subcircuits and rules (H3b, H5).** On the unbiased `rand20` subset, reader Gini ($p = 0.093$–$0.350$) and rule AUROC ($p = 0.268$–$0.553$) are null against random units. Median rule AUROC exceeds 0.70 only when 20 top-correlated units are included (0.72 / 0.82 / 0.90 in L6 / L16 / L27); on `rand20` it is 0.67 / 0.70 / 0.80. The published "median recovery 0.000" was a zero-fill artifact (recovery set to 0 when ablation damage $\le 10^{-10}$); on units with measurable damage the median recovery is 1.50 (L6, $n=5$, all at the 1.5 clip ceiling), 0.53 (L16) and 0.61 (L27), against 0.99, 0.20 and 0.82 for random rules, and no test was preregistered for this subset.
- **Single-neuron steering (H6): 0/21 literal passes in the original run.** The preregistered C2 (Holm $p_{\text{adj}} < 0.001$ and Cohen's $d > 1.5$) cannot be reached with $M = 30$–$100$ controls (minimum attainable Holm $p$ = 21/101 = 0.208). For the three units the first version called strict passes (`L31 N213`, `L31 N445`, `L26 N3317`), C2 is the **only** literal failure, so the original run cannot tell whether they would pass with enough controls. The confirmatory replication decided it: with enough controls `L31 N213` and `L31 N445` pass, and `L26 N3317` fails C4 on fresh data. The amended criteria also left C5's computed Holm values unenforced and tested C4 as $\ge$ instead of $>$.

### What was over-claimed in the first version (now corrected)
- **"H6 confirmed: 3 strict-local passes + 2 deep-broadcast passes".** These used loosened C2/C4/C5 thresholds chosen after the first test results (`git diff 81a0356 b6cbae7`). An unlogged "C5 refresh" changed $m$ from 15 to 25 controls and flipped `L26 N3317` to a pass; its counterfactual patch goes the wrong way ($z = -137$). The "broadcast" category drops C4 entirely.
- **"Native neurons beat SAEs on causal steering".** Gradient-selected comparison: natives win **10/15** (sign test $p = 0.151$). The correlation-selected comparison, omitted from the first version, goes the other way: natives win **7/15** and the SAE mean specificity is higher (0.52 vs. 0.25). The SAEs are badly undertrained (32,768 tokens; 92.7–97.1% dead latents; 588–1,497 live latents, fewer than the 5,120 neurons they decompose), and the "sparsity-matched" readout comparison matched natives to the all-latent density, 14–35× sparser than the live SAE latents. H4 is **inconclusive**.
- **"Boundary-condition momentum physics".** One impulse on one trajectory per dataset, with no control: momentum retention 58.2% against Rayleigh–Bénard walls vs. 117.0% in periodic shear flow. Incompressibility with impermeable walls forces $\int u_y\,dx = 0$ at every height, so 58% retention is only partial enforcement. In shear flow the channel is the streamwise velocity (the loader transposes the field and swaps the velocity components), whose domain mean the unforced periodic equations conserve exactly, so exact physics gives 100% and 117% overshoots it. Post-hoc controls ([`audit_controls.py`](src/gphyt_interp/audit_controls.py), table above) show that the retention is typical of random-neuron impulses and that the RB offset is still well above the unsteered rollout's after 10 steps.
- **"100% zero-shot OOD isolation".** TRL was screened in a pilot before Experiment 1A (commit `ff9f653`); Euler is a boundary-condition shift of a training dataset and was used in Discovery.
- **"Held-out" shear flow.** All shear-flow files, including the replication files, come from the Hugging Face copy of The Well's `shear_flow`. That copy is v1.0, and [its card](https://huggingface.co/datasets/polymathic-ai/shear_flow) warns that about 80% of its validation and test trajectories are exact copies of training trajectories. GPhyT trained on `shear_flow`, so it probably saw most of our shear-flow test trajectories, which can make intact shear-flow errors optimistic and inflate the shear-flow sparsity ratios. Our own splits are unaffected: `--phase data_integrity` finds no duplicate trajectory among the 60 we use ([`results/data_integrity.json`](results/data_integrity.json)). A re-check on the corrected v2.0 split is future work.

---

## Visual Input/Output Comparisons & Plain-English Steering Guide

> **Try it interactively.** The [**Interactive Physics Neuron Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) lets you drag the **steering scalar ($\alpha$)** across **13 genuine `GPhyT-XL` forward passes** (`-12σ` to `+12σ`), switch between **Overlap (Contours + Δ Arrows)**, **Before/After Swipe**, **Ghost Overlay** and **Δ Steered vs. Norm-Matched Random Control**, hover any pixel, drag a 1D cross-section probe, and switch between convection plumes, shear billows and the OOD astrophysics scene. A local live-GPU mode (`uv run python scripts/run_pipeline.py --phase steering_lab`) allows arbitrary $\alpha$ and click-anywhere $2\times 2$ patch steering.

### How to Read Steered Physics Neurons at a Glance (4 Example Neurons)

![Visual Guide for Non-Physicists: How Single Native Neurons Steer GPhyT-XL](reports/figures/fig_steering_guide_layman.png)

Each steering card shows the simulation in its 2:1 tank geometry with a plain-English "How to Read" header and compares: **(1) steered ($+8\sigma$ demo) overlapped with unsteered ($\alpha=0$) contours and Δ arrows** (or $t-1 \to t$ trails for `temporal_rate`), **(2) zoomed spotlight with pixel readout**, **(3) target Δ vs. (4) norm-matched random-control Δ on one color scale**, **(5) 1D tank slice**, **(6) tank-wide mean over `t=1..10` at $\pm 2\sigma$ and $\pm 8\sigma$**, **(7) dose-response vs. the $M=100$ random-control p95 band**, and **(8) localized $2\times 2$ patch Δ**. The $\pm 8\sigma$ panels are visual demos; the statistics use $\pm 2\sigma$.

| Up / Down Flow (`L31 N213 -> vel_y`, `z=+21.8`, step-3 locality 36.9%) | Left / Right Flow, 5 layers deep (`L26 N3317 -> vel_x`, `z=-13.0`) |
| :---: | :---: |
| ![L31 N213 Steering Card](reports/figures/steer_L31_N213_vel_y.png) | ![L26 N3317 Steering Card](reports/figures/steer_L26_N3317_vel_x.png) |

| Counter-Clockwise Swirl (`L26 N3787 -> vorticity`, OOD `z=+12.0`) | Simulation-Clock Rate (`L9 N4765 -> temporal_rate`, 23 layers deep, `z=+13.9`) |
| :---: | :---: |
| ![L26 N3787 Steering Card](reports/figures/steer_L26_N3787_vorticity.png) | ![L9 N4765 Steering Card](reports/figures/steer_L9_N4765_temporal_rate.png) |

| Dial Sweep Animation (`L31 N213`: `-8σ ↔ 0 ↔ +8σ`) | Deep-Interior Dial Sweep (`L26 N3317`: `-8σ ↔ 0 ↔ +8σ`) |
| :---: | :---: |
| ![L31 N213 Dial Sweep](reports/figures/steer_L31_N213_vel_y.gif) | ![L26 N3317 Dial Sweep](reports/figures/steer_L26_N3317_vel_x.gif) |

### Quantitative Result Figures (All Generated from Raw `results/`)

| Figure 7 (audit): H1 Depends on the Aggregation — Per-Trajectory Ratios | Experiment 1A: Steering Effect Sizes vs. Random Controls (`M=30–100`) |
| :---: | :---: |
| ![H1 per-trajectory aggregation](reports/figures/fig7_h1_aggregation.png) | ![Steering Summary](reports/figures/fig_steering_summary.png) |

| Experiment 1B: Sparsity & Privileged Basis ($N=18$, 4 Domains) | Experiment 1B: 32-Layer Selectivity & Kurtosis |
| :---: | :---: |
| ![Sparsity & Privileged Basis](reports/figures/fig1_sparsity_privileged_basis.png) | ![Census & Kurtosis Depth](reports/figures/fig2_census_depth.png) |

| Experiment 1B: Unbiased Subcircuits, AUROC, & Recovery | Run 2: Cross-Scale Sparsity (`S -> M -> L -> XL`, $N=18$) |
| :---: | :---: |
| ![Subcircuits & Recovery](reports/figures/fig3_subcircuits_recovery.png) | ![Cross-Scale Cleanliness](reports/figures/fig4_cross_scale.png) |

| Run 3: 12 BatchTopK SAEs & 12-Observable Lasso Probes | Run 4: Controlled Ablations, Impulse Tests, Recovery Fine-Tuning |
| :---: | :---: |
| ![BatchTopK SAEs & Probes](reports/figures/fig5_sae_and_probes.png) | ![Run 4 Ablations](reports/figures/fig6_ablations_and_recovery.png) |

---

## Side-by-Side Evaluation Tables (Source: `results/*.json`)

### 1. Single-Neuron Steering (`GPhyT-XL`, Experiment 1A; full 21-neuron table in [`generated_tables.md`](reports/tables/generated_tables.md))

| Neuron | Observable | $\rho$ | $z_{\text{rn}}$ ($M$) | $p_{\text{perm}}$ | Shapiro $p$ | $z_{\text{rd}}$ | $2\times 2$ Loc (Step-3) | OOD $z$ | Literal H6 | Amended (post hoc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `L31 N213` | `vel_y` | +1.00 | +21.77 (100) | `0.0099` | `5.8e-14` | +6.94 | 100.0%† (36.9%) | +5.61 | fail (C2) | pass |
| `L31 N445` | `vel_x` | +1.00 | +13.75 (100) | `0.0099` | `1.9e-12` | +10.03 | 100.0%† (15.4%) | +14.58 | fail (C2) | pass |
| `L26 N3317` | `vel_x` | -1.00 | -13.01 (100) | `0.0099` | `1.6e-06` | -12.70 | 60.0% (28.7%) | -8.95 | fail (C2) | pass only after the unlogged C5 refresh |
| `L26 N886` | `vorticity` | -1.00 | -14.62 (100) | `0.0099` | `0.39` | -13.58 | 51.2% (30.5%) | -5.11 | fail (C2, C4, C5) | "broadcast" (drops C4) |
| `L26 N3787` | `vorticity` | +1.00 | +9.96 (100) | `0.0099` | `0.48` | +8.17 | 36.1% (22.3%) | +11.97 | fail (C2, C4) | "broadcast" (drops C4) |
| `L9 N4765` | `temporal_rate` | +1.00 | +13.88 (100) | `0.0099` | `0.84` | +11.44 | 12.2% (10.5%) | +7.28 | fail (C2, C4) | global (C1/C2/C3/C5 amended) |
| `L9 N1899` | `temporal_rate` | +1.00 | +12.94 (100) | `0.0099` | `0.97` | +11.67 | 12.5% (12.4%) | +6.35 | fail (C2, C4) | global (C1/C2/C3/C5 amended) |
| `L27 N792` | `vel_y` | +1.00 | +10.79 (100) | `0.0099` | `1.7e-12` | +12.64 | 57.3% (33.3%) | +21.86 | fail (C2, C4) | partial (fails C4/C5) |
| `L24 N1574` | `abs_divergence` | -0.21 | +3.66 (30) | `0.0323` | `0.91` | +3.87 | 29.2% (12.9%) | +7.79 | fail (C1, C2, C4, C5) | fails ID C1/C2 |

*† `L31` 1-step locality is 100% by construction (patchwise `LinearDetokenizer`); only step-3 retention and the `L26` values are informative. $p_{\text{perm}} = 0.0099 = 1/101$ is the smallest value attainable with 100 controls. The M=100 subset was exactly the M=30 winners on the same test set.*

### 2. Functional Sparsity & Privileged Basis (`GPhyT-XL`, $N_{\text{test}}=18$ Trajectories, Total-Field NMSE / Intact, Pooled Ratio-of-Means)

| Regime | Native Top-$K$ | Random Orth $Q$ | Discovery PCA | Random-$K$ | Complement | Holm $p_{\text{adj}}$ ($Q$ vs Native) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Step Top-5%** (95% ablated) | 2.767× | 6.145× | **1.153×** | 74.602× | 2.62× | `2.67e-05` |
| **1-Step Top-10%** (90% ablated) | 1.348× | 3.546× | **0.995×** | 31.970× | 4.70× | `2.67e-05` |
| **1-Step Top-20%** (80% ablated) | 0.970× | 2.089× | **0.960×** | 10.083× | 23.03× | `2.67e-05` |
| **10-Step Midpoint Top-10%** | 11.102× | 49.995× | **1.444×** | 126,132× | 1,181× | `p_raw = 3.81e-06` |
| **10-Step Midpoint Top-20%** | 1.606× | 22.924× | **1.225×** | 13,233× | 45,850× | `p_raw = 3.81e-06` |
| *Top-20%, median per trajectory (audit)* | *1.56× [1.54, 2.69]* | | *1.36×* | | | |
| *Top-20%, median of 6 ID trajectories (audit)* | *68.4×* | | | | | |

*Pooled ratios are dominated by TRL (97.5% of the denominator at Top-20%). Per dataset at Top-20%: RB 5.43×, SF 83.26×, Euler 3.42×, TRL 0.89×. The metric is total-field NMSE; the preregistered per-channel NMSE was not saved for sparsified conditions. Top-$K$ ranks by $|a-\bar a|$, not the preregistered $|a|$.*

### 3. Cross-Scale, SAEs (3 Seeds), Probes, & Controlled Ablations

| Benchmark / Ablation | Native / Treatment | Baseline / Control | Audited reading |
| :--- | :---: | :---: | :--- |
| **Cross-Scale Top-10% (`S -> M -> L -> XL`, $N=18$)** | `3.439× -> 2.203× -> 1.690× -> 1.335×` | Orth-$Q$: `25.13× -> 3.42×` | $\rho = +1$, $n=4$, one-sided $p = 0.0417$; not monotone within RB or SF |
| **BatchTopK SAEs (`L6 / L16 / L27`, 3 seeds, 32k tokens)** | Density-matched native selectivity (legacy): `0.155 / 0.129 / 0.187` | SAE (`L0≈38`): `0.215 / 0.249 / 0.272` | 0.0% near-copies; the density match used the all-latent density, so natives were 14–35× sparser than live SAE latents; SAEs undertrained |
| **SAE replacement** | Full-SAE splice | Whole-layer mean ablation | Recovers only 67–84% of mean-ablation damage |
| **Steering head-to-head (`L6, L16, L27`)** | Gradient-selected: native wins `10 / 15` | Correlation-selected: native wins `7 / 15` | Sign tests $p = 0.151$ and $0.696$; inconclusive |
| **$L_1$ Lasso Probes (`L16`, 12 observables)** | ~44–64 neurons: `vel_x 0.829`, `vel_y 0.812`, `vort 0.787` | Single neuron: `vort 0.150` | 3 train / 3 test trajectories, fixed $\alpha$, no control task |
| **GELU Sign Split (`GPhyT-XL`, $N=18$)** | Clamp negative trough to 0: `1.1811×` | Clamp positive tail to 0: `90.77×` | Pooled ratio; clamping to 0 does not isolate a "sparse positive tail" |
| **Impulse rollout (`L31 N213`, $t_0=195$)** | Wall-BC `RB`: `58.2%` retention | Periodic-BC `SF`: `117.0%` retention | One trajectory per dataset, no control; the post-hoc controls find the retention typical of random-neuron impulses |
| **Top-10% Recovery FT (`GPhyT-S`, `--phase run4_ft`)** | Post-FT 10-step: `6.574×` | Pre-FT 10-step: `102.14×` | `15.5×` gain (seed 42; seeds 43/44 in the post-hoc controls table); dense trade-off `2.36×` |

---

## Data Flow When You Run the Project

```mermaid
flowchart LR
    A["Well HDF5 splits + analytical PDEs<br/>(per-phase file allow-list in config.py)"] --> B["GPhyT checkpoints<br/>(XL bf16 main + S/M/L)"]
    B --> C["src/gphyt_interp/hooks.py<br/>(post-GELU hook engine)"]
    C --> D["scripts/run_pipeline.py<br/>(run0 … run4_ft, audit_reanalysis,<br/>audit_controls, run5_h6_replicate)"]
    D --> E["results/*.json & *.npz<br/>(single source of truth)"]
    D --> F["FastAPI live dashboard<br/>(http://127.0.0.1:8765)"]
    E --> G["scripts/generate_artifacts.py<br/>(one-command build)"]
    G --> H["reports/paper.pdf, figures/, tables/,<br/>README result blocks, site/ atlas"]
```

1. **Data & model loading (`data_loader.py`, `model_loader.py`).** Streams trajectory-disjoint Discovery/Validation/Test windows (`4×256×128×5`) with z-score normalization from GPhyT's `stats.yaml`, canonical axis alignment and Euler $\mathbf{u}=\mathbf{m}/\rho$ recovery. Each phase reads an explicit file allow-list (`config.py`), so files added later (the replication data) cannot leak into earlier phases.
2. **Hooks & attribution (`hooks.py`, `observables.py`, `steering.py`).** Intercepts post-GELU activations in all 32 blocks for Top-$K$, weak-band, Orth-$Q$ and PCA interventions, field-space projection, gradient screening, and steering against norm-matched controls.
3. **Training, probing & ablations (`sae_baseline.py`, `subcircuits.py`, `eval_descriptions.py`, `experiments.py`).** Trains BatchTopK SAEs, fits L1 probes, runs linearized-LN subcircuits and Leiden modes, and fine-tunes `GPhyT-S`, streaming live metrics to `dashboard.py`.
4. **Audit (`audit_reanalysis.py`, `audit_controls.py`, `h6_replication.py`).** Re-evaluates every hypothesis against the literal preregistered rule (offline, from stored results), runs the post-hoc Run-4 controls, and runs the resumable confirmatory H6 replication (per-unit checkpoints in `results/run5_h6_replication/`).
5. **Artifact regeneration (`scripts/generate_artifacts.py`, `audit_artifacts.py`).** Reads raw `results/` to rebuild every PNG, GIF, Markdown/LaTeX table, LaTeX macro (`generated_macros.tex`), the README scoreboard/replication blocks, and the web bundle.

### Run Matrix (full details: [`reports/planned-runs.md`](reports/planned-runs.md))

| Run | Phase | Model | Data | Method | Controls / baselines | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0 | `run0` | XL, L, M, S | RB, SF, Euler, TRL | VRAM fit, intact 1-step / 10-step error vs. persistence | Persistence forecast | Done |
| R1A | `run1_steer` | XL bf16 | Discovery → Validation → Test (ID + TRL) | Gradient screen over 163,840 neurons × 11 observables, steering of 21 frozen candidates | 30 (top 8: 100) norm-matched random neurons and directions | Done; literal H6 0/21 |
| R1B | `run1_clean` | XL bf16 | 18 test trajectories | Top-$K$ ablation, Cayley rotation, census, subcircuits, detection/recovery | Complement, Random-$K$, Haar-$Q$, PCA, random orthogonal directions | Done (pre-audit code); clean re-run R7.1 reproduces it exactly |
| R2 | `run2` | S, M, L, XL | Same splits | Cross-scale sparsity and census | Same per scale | Done |
| R3 | `run3` | XL bf16 | Discovery (train) → Test | 12 BatchTopK SAEs (3 depths × 3 seeds + $k$ sweep), L1 probes | Natives, random orthogonal, PCA | Done; undertrained |
| R4 | `run4`, `run4_ft` | XL; S for fine-tune | ID test | Zero/mean, GELU sign, add/clamp, impulse, pairs, recovery fine-tune | Main configuration | Done; descriptive |
| RA.0 | `audit_reanalysis` | none (offline) | Existing results | Literal preregistered rules for every hypothesis | As original | Done |
| **R5.1** | `run5_h6_replicate` | XL bf16 | **18 fresh trajectories** (RB Ra 1e8/1e9, SF Re 5e4/1e5) | 7 headline units, all five criteria, literal thresholds | All 5,119 layer neurons + 7,500 directions; 1,000 C5 controls | Done 2026-12-07: 2/7 literal (both layer 31, trivial locality), 0/7 strict |
| R5.2 | same phase | XL bf16 | Same fresh data | 21 candidates, amended validator (exploratory) | 100 neurons + 100 directions | Done: 2/21 amended passes + 3 "broadcast" |
| R6.1 | `audit_controls` | XL; S | ID test, 3 developed $t_0$ | Impulse + RB $\int u_y\,dx$ check, pair additivity, fine-tune seeds 43/44 (post hoc) | 20 random-neuron impulses, 30 random pairs | Done 2026-12-07; descriptive (see controls table) |
| R7.1 | `run1_clean` | XL bf16 | Original study files (`file_set="study"`) | R1B from committed code + per-channel NMSE, $\lvert a\rvert$ ranking, round-trip floor | As R1B | Done 2026-12-07: reproduces the stored files exactly; R1.6 floor added |

---

## Installation, Setup, & Full Reproduction

### Prerequisites
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/); a CUDA GPU (tested on an NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB, PyTorch 2.11 + CUDA 12.8); optional MiKTeX/TeX Live (`pdflatex`) to rebuild `reports/paper.pdf`. The confirmatory replication downloads 5.55 GB of extra Well files.

### Quickstart

```powershell
# 1. Clone repository
git clone https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability.git
cd general-physics-transformer-neuron-interpretability

# 2. Configure local storage paths
Copy-Item .env.example .env
# Edit .env to set GPHYT_DATA_DIR, GPHYT_CKPT_DIR, HF_HOME

# 3. Install pinned dependencies into the local .venv
uv sync

# 4. Run the test suite + lint
uv run pytest -q
uv run ruff check --select F src scripts tests

# 5. Regenerate ALL figures, GIFs, tables, macros, README result blocks and the web atlas from results/
uv run python scripts/generate_artifacts.py

# 6. (Optional) Local live-GPU Steering Lab (http://127.0.0.1:8765)
uv run python scripts/run_pipeline.py --phase steering_lab --variant XL

# 7. (Optional) Re-run experimental phases on GPU
uv run python scripts/run_pipeline.py --phase run0
uv run python scripts/run_pipeline.py --phase run1_steer --variant XL
uv run python scripts/run_pipeline.py --phase steering_sweeps --variant XL
uv run python scripts/run_pipeline.py --phase run1_clean --variant XL
uv run python scripts/run_pipeline.py --phase run2
uv run python scripts/run_pipeline.py --phase run3 --variant XL
uv run python scripts/run_pipeline.py --phase run4 --variant XL
uv run python scripts/run_pipeline.py --phase run4_ft --variant S

# 8. (Optional) Audit phases: offline re-analysis, post-hoc controls, confirmatory H6 replication (5.7 h of GPU time here, resumable)
uv run python scripts/run_pipeline.py --phase audit_reanalysis
uv run python scripts/run_pipeline.py --phase audit_controls
uv run python scripts/run_pipeline.py --phase run5_h6_replicate
uv run python scripts/run_pipeline.py --phase run1_clean --variant XL --results-subdir run1_clean_rerun  # keeps the original run1_*_XL.json intact
uv run python scripts/run_pipeline.py --phase run1_consistency --results-subdir run1_clean_rerun  # leaf-by-leaf comparison with the stored files
uv run python scripts/run_pipeline.py --phase run1_steer --variant XL --frozen-from results/run1_steering_verified_XL.json --results-subdir run1a_reverify  # re-verify the published 21-candidate shortlist (not re-run here)
uv run python scripts/run_pipeline.py --phase data_integrity  # CPU only: duplicate-trajectory check

# 9. (Optional) Rebuild the LaTeX paper
Push-Location reports; pdflatex -interaction=nonstopmode paper.tex; pdflatex -interaction=nonstopmode paper.tex; Pop-Location
```

---

## Repository Structure & Features

- **`src/gphyt_interp/`**: modular library — data and model (`config.py`, `data_loader.py`, `model_loader.py`), hooks and metrics (`hooks.py`, `observables.py`, `sparsity.py`, `census.py`, `subcircuits.py`, `eval_descriptions.py`, `stats.py`), steering (`steering.py`, `steering_viz_data.py`, `steering_plots.py`, `steering_server.py`), baselines (`sae_baseline.py`), orchestration (`experiments.py`, `pipeline.py`, `dashboard.py`, `logging_utils.py`), audit (`audit_reanalysis.py`, `audit_controls.py`, `h6_replication.py`, `audit_artifacts.py`), and docs metadata (`glossary.py`, `viz_metadata.py`).
- **`scripts/`**: CLI orchestrator (`run_pipeline.py`), artifact builder (`generate_artifacts.py`), checkpoint/Well downloader (`fast_download.py`).
- **`tests/`**: unit and integration tests (data splits, hooks, observables, SAEs and statistics, subcircuits, steering visualizations, pipeline smoke test, audit re-analysis, audit controls, H6 replication, artifact LaTeX safety).
- **`third_party/General-Physics-Transformer/`**: vendored official GPhyT architecture ([MIT License](https://github.com/FloWsnr/General-Physics-Transformer)).
- **`reports/`**: [`paper.pdf`](reports/paper.pdf) / [`paper.tex`](reports/paper.tex), [`summary.md`](reports/summary.md), [`literature-review.md`](reports/literature-review.md), [`state-of-the-art-review.md`](reports/state-of-the-art-review.md), [`preregistration.md`](reports/preregistration.md) + [audit addendum](reports/preregistration-addendum-2026-12-06.md), [`planned-runs.md`](reports/planned-runs.md), experiment reports (`reports/experiments/`), reviews (`reports/reviews/`: the [independent audit of 2026-12-06](reports/reviews/independent-audit-2026-12-06.md) supersedes the [earlier audit of 2026-12-05](reports/reviews/independent-scientific-audit-2026-12-05.md)), generated figures and tables.
- **`docs/`**: [`architecture.md`](docs/architecture.md) and the generated [`glossary.md`](docs/glossary.md).
- **`site/`**: static GitHub Pages Neuron Atlas & Steering Lab.
- **`results/`**: raw JSON and NPZ outputs (single source of truth).
- **Technologies**: Python 3.12 (`uv`), PyTorch 2.11 (CUDA 12.8, `bfloat16`), `einops`, `h5py`, `scipy`, `scikit-learn`, `igraph` + `leidenalg`, `matplotlib`, `imageio`, `FastAPI` + `uvicorn`, `huggingface-hub`, LaTeX (`pdflatex`).

---

## Completed Milestones & To-Do

- [x] **Stages 0–2**: scaffolding, literature and SoTA reviews, preregistration (H1–H6), `src/gphyt_interp/` engine, live dashboard.
- [x] **Run 0**: `GPhyT-XL` (`bfloat16`) intact baseline on 42 Well trajectories.
- [x] **Experiment 1A**: 163,840-neuron screen, 21 frozen candidates verified against $M=30$–$100$ random controls.
- [x] **Experiment 1B**: sparsity (1-step and 10-step) with PCA, $SO(128)$ rotation, census, `rand20` subcircuits and rule recovery.
- [x] **Run 2**: 4-scale sweep (`S -> M -> L -> XL`).
- [x] **Run 3**: 12 BatchTopK SAEs (3 seeds), 12-observable L1 probes, SAE-vs-native steering.
- [x] **Run 4**: zero vs. mean ablation, GELU sign split, clamp vs. add, pair circuits, impulse tests, `GPhyT-S` recovery fine-tuning.
- [x] **Independent audit (2026-12-06)**: literal re-evaluation of every hypothesis, 19-item deviation log, relabelled figures and verdicts, per-phase data allow-list, raw (unclipped) recovery storage, corrected SAE labels and density matching.
- [x] **Corrected Hugging Face cards** (generated from the same results as the paper) and a literal-vs-published scoreboard on the website.
- [x] **Confirmatory H6 replication** on 18 fresh trajectories: 2/7 literal (layer 31 only), 0/7 strict.
- [x] **Post-hoc Run-4 controls** (`--phase audit_controls`): impulse vs. norm-matched random neurons on more trajectories, RB $\int u_y\,dx$ constraint, random-pair additivity null, fine-tune seeds 43/44.
- [x] **Clean re-run of Run 1 from committed code** (`--phase run1_clean`) to close the provenance gap (stored files contain a key no committed code writes) and save the preregistered per-channel NMSE.
- [ ] **Screen-pool null** (addendum §2.5, not run): compare each headline unit with the other top-1% gradient-screened neurons for the same observable.
- [ ] **Stronger steering null**: compare selected native neurons with PCA components and decoder directions of a properly trained SAE chosen by the same screen.
- [ ] **Properly trained SAEs** ($\ge 10^7$ tokens) and the never-run H4(ii) ablation test.
- [ ] **Shear-flow v2.0 re-check**: re-run the shear-flow evaluations on The Well's corrected v2.0 split (`the-well-download --dataset shear_flow`), whose test trajectories do not duplicate training ones.

---

## Key References & Prior Work Built Upon

- Wiesner, F., Gray, Z. J., Wessling, M., & Baek, S. (2025). *Towards a Physics Foundation Model* (GPhyT). [arXiv:2509.13805](https://arxiv.org/abs/2509.13805) · [GitHub](https://github.com/FloWsnr/General-Physics-Transformer) · [Hugging Face](https://huggingface.co/flwi/Physics-Foundation-Model)
- Cammarata, N. (2026). *Neural Networks Are Already Clean*. Goodfire. [already-clean.goodfire.com](https://already-clean.goodfire.com/)
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an Interpretable Basis*. Goodfire. [goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
- Ohana, R., et al. (2024). *The Well: A Large-Scale Collection of Diverse Physics Simulations for Machine Learning*. [arXiv:2412.00568](https://arxiv.org/abs/2412.00568)
- Rosenfeld, K., & Sonnewald, M. (2026). *Sparse Probes and Murky Physics: A Case Study of Interpretability Challenges in a Foundation Model for Continuum Dynamics*. [arXiv:2606.11657](https://arxiv.org/abs/2606.11657)
- Tolooshams, B., Shen, A., & Anandkumar, A. (2025). *Mechanistic Interpretability with Sparse Autoencoder Neural Operators*. [arXiv:2509.03738](https://arxiv.org/abs/2509.03738)
- Patil, N. N., Eshwar, R. A., & Honnavar, G. V. (2026). *PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders*. [arXiv:2609.07061](https://arxiv.org/abs/2609.07061)
- Qi, Z., & Earls, C. (2026). *Mechanistic Interpretability and Causal Feature Steering of Neural Quantum States via Sparse Autoencoders*. [arXiv:2607.01336](https://arxiv.org/abs/2607.01336)
- Bussmann, B., Leask, P., & Nanda, N. (2024). *BatchTopK Sparse Autoencoders*. [arXiv:2412.06410](https://arxiv.org/abs/2412.06410)
- Rajamanoharan, S., et al. (2024). *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*. [arXiv:2407.14435](https://arxiv.org/abs/2407.14435) (cited to distinguish JumpReLU from the BatchTopK SAEs used here)
- Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., & Bertsimas, D. (2023). *Finding Neurons in a Haystack: Case Studies with Sparse Probing*. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610)
- Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
- Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. [Transformer Circuits](https://transformer-circuits.pub/2023/monosemantic-features)
- Elhage, N., et al. (2022). *Toy Models of Superposition*. [Transformer Circuits](https://transformer-circuits.pub/2022/toy_model/index.html)
- Mezzadri, F. (2007). *How to Generate Random Matrices from the Classical Compact Groups*. [arXiv:math-ph/0609050](https://arxiv.org/abs/math-ph/0609050)
- Phipson, B., & Smyth, G. K. (2010). *Permutation P-values Should Never Be Zero*. [DOI:10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585)
- Besag, J., & Clifford, P. (1991). *Sequential Monte Carlo p-values*. Biometrika 78(2). [DOI:10.1093/biomet/78.2.301](https://doi.org/10.1093/biomet/78.2.301)
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. [Scandinavian Journal of Statistics](https://www.jstor.org/stable/4615733)
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: Guaranteeing Well-Connected Communities*. [arXiv:1810.08473](https://arxiv.org/abs/1810.08473)
- Hunt, J. C. R., Wray, A. A., & Moin, P. (1988). *Eddies, Streams, and Convergence Zones in Turbulent Flows*. [NASA CTR-S88](https://ntrs.nasa.gov/citations/19890015184)
- Lones, M. A. (2021). *How to Avoid Machine Learning Pitfalls*. [arXiv:2108.02497](https://arxiv.org/abs/2108.02497)
- Lipton, Z. C., & Steinhardt, J. (2018). *Troubling Trends in Machine Learning Scholarship*. [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)
