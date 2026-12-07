# Independent Audit (NeurIPS-style review) of the GPhyT Native-Neuron Study — 2026-12-06

**Reviewer:** Claude Code, the audit agent, acting on the author's instructions. Earlier audits in this folder were deliberately **not** used: every check below was redone from code, raw results and sources.
**Scope:** paper (`reports/paper.tex`), code (`src/gphyt_interp/`, `scripts/`), math, raw results (`results/`), README, docs, site, Hugging Face cards and figures.
**Companion files:**
- [`../preregistration-addendum-2026-12-06.md`](../preregistration-addendum-2026-12-06.md): literal evaluation rules and the confirmatory H6 replication. It was committed before any new data or GPU run.
- `results/audit_reanalysis_XL.json`: every audit statistic, written by `--phase audit_reanalysis`.
- `reports/tables/generated_tables.md`: the scoreboard and replication tables, generated from the results files.

All numbers below are copied from those generated files. If a number here and a generated file disagree, the generated file is authoritative.

---

## 1. Summary of the submission (as of 2026-12-05)

The study tests whether the post-GELU MLP neurons of the General Physics Transformer are "already clean" in the sense of the Goodfire essays ([Cammarata 2026](https://already-clean.goodfire.com/); [Tigges et al. 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)). The model is GPhyT ([Wiesner et al. 2025](https://arxiv.org/abs/2509.13805)): mainly XL (795.81M parameters, 32 layers, 163,840 neurons), with S/M/L for a scale trend. "Clean" was operationalised as six preregistered hypotheses:

| Hypothesis | What it tests |
|---|---|
| H1 | functional sparsity |
| H2a | basis privilege vs. random rotations / PCA |
| H2b | kurtosis-rotation recovery |
| H3 | selectivity, subcircuits and scale |
| H4 | SAEs vs. neurons |
| H5 | rule detection and recovery |
| H6 | causal single-neuron steering |

The data are 42 trajectories from four datasets of [The Well](https://arxiv.org/abs/2412.00568). The published paper claimed:
- H1, H3c and H6 **confirmed**.
- H2a **split**.
- H2b, H3a, H3b and H5 **falsified**.
- A unifying principle, "Distributed Readout vs. Sparse Native Causal Actuation".

## 2. Overall assessment

| | Original (2026-12-05) | Revised (2026-12-06, this audit) |
|---|---|---|
| Soundness | 1/4: headline verdicts contradict the literal preregistration | 3/4: literal and amended verdicts reported side by side; one confirmatory test |
| Presentation | 2/4: heavy overclaiming ("independently audited", "decisive", "obeys BC physics") | 3/4 |
| Contribution | 2/4 | 2/4 (honest negative/mixed result plus audit methodology) |
| Overall | 3 (reject): conclusions not supported as stated | 5 (borderline): acceptable as a preregistered negative/mixed-result study; the replication is now reported (§14) |
| Confidence | 4/5 | 4/5 |

## 3. Strengths

1. **Preregistration and split hygiene.**
   - The hypotheses, primary metrics and falsification criteria were written down before Run 0.
   - Splits are trajectory-disjoint, verified from `split_provenance` in every result file.
   - Normalisation comes from The Well's `stats.yaml`.
   - TRL is absent from GPhyT's training list (`third_party/General-Physics-Transformer/gphyt/train/train.yml`).
2. **Breadth of controls.** The study uses three Haar-random rotations (Mezzadri 2007), Discovery PCA, random-K, complement, residual-norm-matched random neurons and random directions, unbiased `rand20` subsets, and a 4-scale sweep.
3. **Raw outputs are saved** (per-trajectory values, control draws). This made the audit's literal re-evaluation possible without re-running the model.
4. **Some negative results were reported honestly** in the original: H3a, H3b and PCA ≥ native.

## 4. Weaknesses, by severity (with fix status)

### Critical (changed a headline verdict)

| # | Finding | Evidence | Fix |
|---|---|---|---|
| C1 | **H1 "confirmed" rests on a pooled ratio-of-means that the OOD dataset dominates.** TRL supplies 97.5% of the pooled intact-NMSE denominator. The median per-trajectory Top-20% ratio on the 6 ID trajectories is 68.4×, and all 6 are above the preregistered 2.0× bound (minimum 4.42×). All 9 non-TRL trajectories are above 2.0×. TRL median: 0.875×. Pooled: 0.970×. | `audit_reanalysis_XL.json → h1`; fig7 | Literal verdict "falsified in-distribution"; fig7 added; paper/README/scoreboard rewritten |
| C2 | **H6 "confirmed" used criteria loosened after unblinding.** (a) C2 became \|z\|>1.5 plus raw p_perm<0.05, instead of Holm p_adj<0.001 and Cohen's d>1.5. (b) C4 became ≥ instead of >. (c) C5 used raw p; the computed Holm values were patch p_adj=1.0 and ablation p_adj ≥0.81. (d) Cohen's d was never computed. | `git diff 81a0356 b6cbae7`; `steering.py` | Literal flags computed: **0/21 pass**. Literal and amended columns everywhere; amended labelled post hoc |
| C3 | **The literal H6 threshold was unattainable by design.** Phipson–Smyth p_min = 1/(M+1), so Holm over 21 candidates with M=100 gives at least 21/101 = 0.208. The flip side: under the directional reading of C5, L31 N213, L31 N445 and L26 N3317 (C4 locality 60.02% > 60%) fail **only** C2, so the original run is uninformative about them rather than negative. | `audit_reanalysis → h6.min_attainable_p_adj_c2`, `h6.candidates[*].literal` | Stated in paper; replication uses complete enumeration |
| C4 | **Selection on the test set.** The M=100 "high-power" subset was exactly the M=30 test winners. An unlogged "C5 refresh" (m 15→25) flipped L26 N3317 to PASS. The v2 log says `passes_h6=false, 2 strict + 2 broadcast`. | logs, `results/run1_steering_verified_XL.json` | Confirmatory replication on fresh data (addendum §2) |
| C5 | **H2b "falsified" used a post-hoc rule** ("0% axes > 0.8"). The preregistered p-value rule passes: cos 0.253–0.281 vs. null 0.2402 (sd 0.0025), p = 1/1001 in each layer, Holm 0.003. | `audit_reanalysis → h2b` | Verdict "supported as written (weak)"; deviations listed |

### Major

| # | Finding | Fix |
|---|---|---|
| M1 | **H5 "median recovery 0.000" is an artefact.** `eval_descriptions.py` set recovery to 0 whenever single-neuron ablation damage ≤ 1e-10, which is the case for most units. Restricted to positive damage, the medians are 1.50 (L6, n=5), 0.53 (L16, n=20) and 0.61 (L27, n=17). | Raw unclipped recovery and damage are now stored beside the legacy value (commit `4d6967b`). Paper text rewritten |
| M2 | **H3c had no p-value.** n=4, ρ=+1 → exact one-sided p = 1/24 = 0.0417; the paper's "0.0833" is the two-sided value. Per dataset, RB ρ=+0.4 and SF ρ=+0.2 (not monotone). The other preregistered metric, mean peak Spearman selectivity (H3a definition), also has ρ=+1 (0.447→0.468), but random orthogonal directions rise too (0.474→0.484, ρ=+1) and stay above the natives, so that trend is not native-specific (post-hoc control; native−random gap ρ=+0.8, p=0.167). The non-preregistered Pearson |r| variant has ρ=−0.8. S ran in fp32, the others in bf16. | Reported |
| M3 | **The SAE baseline is badly undertrained.** It saw 32,768 tokens, orders of magnitude below the reference budgets ([Bussmann et al. 2024](https://arxiv.org/abs/2412.06410); [Gao et al. 2024](https://arxiv.org/abs/2406.04093)). 92.7–97.1% of latents are dead; only 588–1,497 are alive, fewer than 5,120 neurons. H4 is inconclusive. | Labelled undertrained everywhere; limitation |
| M4 | **SAE mislabelled "JumpReLU BatchTopK".** The code uses one global calibrated inference threshold (Bussmann §3.1), not per-latent JumpReLU thresholds ([Rajamanoharan et al. 2024](https://arxiv.org/abs/2407.14435)). The FVU labelled "per-feature" is total-variance FVU. | Relabelled in code docstrings, glossary, figures and paper (commit `4d6967b`) |
| M5 | **The "sparsity-matched" selectivity comparison was biased.** Natives were matched to the SAE's all-latent density, dead latents included, so they are 14–35× sparser than the live SAE latents. | Code now matches live latents; Run 3 not re-run, so no conclusion is drawn |
| M6 | **The correlation-selected SAE-vs-native steering comparison was omitted.** Natives win only 7/15 there (mean spec 0.25 vs. 0.52). The reported gradient-selected comparison is 10/15 (sign p=0.151; Wilcoxon p=0.018; neither preregistered). | Both reported |
| M7 | **Unspecified data.** The loader globbed every file on disk. That pulled in an RB Ra=1e6 file, which supplies 2 of the 4 RB test trajectories and the two highest RB ratios, and 9 TRL files. | Per-phase allow-lists: the `files` / `replication_files` lists of `CURATED_WELL_DATASETS` in `config.py` |
| M8 | **The "100% isolated OOD" claim is false.** TRL was screened in the exploratory pilot (commit `ff9f653`, `reports/progress.md` at that commit), which motivated the shortlisting rule. Euler was preregistered as zero-shot OOD but used in Discovery. | Corrected in paper/README |
| M9 | **Provenance gap.** Result JSONs contain `loss_convention`, which no committed code writes, and `run1_sparsity_XL.json` predates commit `0e8ba65`. | **Closed 2026-12-07:** the clean re-run reproduces every stored Run-1 number exactly (§16) |
| M10 | **"Boundary-condition physics" over-interpretation.** In incompressible flow, periodic in x between impermeable walls, ∫u_y dx = 0 at every height (§8). A retained horizontally uniform u_y offset violates the constraint, and the test had n=1 window per dataset with no control. In shear flow the canonical `vel_y` channel is the streamwise velocity (transpose + component swap in the loader), and the unforced periodic equations conserve its domain mean exactly, so exact physics predicts 100% retention; the reported 117.0% overshoots it. | Post-hoc impulse control (`--phase audit_controls`) |
| M11 | **H1 metric deviations.** (a) Per-channel NMSE (the preregistered primary metric) was not saved for sparsified conditions. (b) Ranking used \|a−ā\|, not \|a\|. (c) The quiescent t0=0 window was included. (d) The 10-step NMSE pools all frames. (e) PCA used 2,048 tokens (rank ≤ 2,048). (f) There is no identity-rotation control. | Fixed and run (§16): H1 stays falsified on per-channel NMSE (developed windows: ID median 76.5×, 6/6 above 2.0×); \|a\| ranking is worse; final-step 10-step ratio 22.2×; full-rank PCA beats native more often; the round-trip floor is ≈ 1 pooled |
| M12 | **Shear-flow "held-out" data probably overlap GPhyT's training data** (found 2026-12-07). Every shear-flow file, replication files included, is from the Hugging Face copy of The Well's `shear_flow`, which is v1.0. Its [card](https://huggingface.co/datasets/polymathic-ai/shear_flow) says about 80% of validation and test trajectories are exact copies of training trajectories (same parameters, same initial condition). GPhyT's `train.yml` lists `shear_flow`. Intact SF error (MSE 1.9e-5) may therefore be optimistic, and the SF sparsity ratios (83× at Top-20%), which divide by it, inflated. The SF persistence ratio (0.203×, vs. RB 0.051×) shows no obvious memorisation, but this is not a test. Not per-trajectory verified (training split not downloaded). The RB, TRL and Euler cards carry no such warning. | Limitation in paper, README, summary; `--phase data_integrity` shows 0 duplicate trajectories among the 60 we use, so our internal splits and the replication's selection-independence are unaffected; v2.0 re-check listed as future work |

### Minor

- **H3a.**
  - The test runs on Discovery windows.
  - It is a paired Wilcoxon over 32 layer means, although the text said Mann–Whitney.
  - "Tail purity" is dataset purity.
  - Kurtosis definitions are mixed: raw in H2b, excess in the census.
- **Taylor reconstruction.** The docstring claimed < 1e-4, but the stored max is 0.078 on bf16 caches (`run1_subcircuits_XL.json`). Fixed.
- **Lasso probes.** They use 3 training and 3 test trajectories, a fixed α, no CV and no control task; they are now labelled descriptive.
- **Synthetic PDE Δt probe.** It is non-specific: 8 of the 9 probed neurons have \|ρ\|=1. The inputs are not z-scored and the stimuli are not exact PDE solutions.
- **GELU sign ablation.** It is pooled and removes very different activation mass in the two conditions.
- **Hand-typed numbers in the paper.** These included 14.3×, 2.58×, +39–94%, W=171, p=7.6e-6, p=7.7e-3, 2.55×, 3.75×, 96% lens alignment (no source in results) and p95 0.23. All were removed or replaced by generated macros.
- **Citation.** The "~88% SAE near-copy" figure attributed to Goodfire could not be located in either essay and was removed.

## 5. Per-hypothesis verdicts (literal vs. as published)

The generated table is `reports/tables/tab_scoreboard.tex` (markdown copy in `generated_tables.md`).

| Hyp. | As published 2026-12-05 | Literal (audit) |
|---|---|---|
| H1 | Confirmed | **Falsified in-distribution**; holds only on OOD TRL; aggregation-dependent |
| H2a | Split | Supported vs. Q and random-K (Holm 2.67e-5); **not vs. PCA** (7/18 at K=20%, p=0.617) |
| H2b | Falsified | **Passes the preregistered p-rule** (weak effect; SO(128); random-matrix null) |
| H3a | Falsified | Falsified (unchanged) |
| H3b | Falsified | Falsified (unchanged) |
| H3c | Confirmed | ρ=+1, one-sided p=0.0417 (n=4); weak |
| H4 | Split | Not met; **inconclusive** (undertrained SAEs; selection-dependent) |
| H5 | Falsified (median recovery 0) | AUROC > 0.70 at L16/L27 but not above random rules → not supported; recovery uninterpretable |
| H6 | Confirmed (3 + 2) | **0/21 literal**; amended 3 + 2 (post hoc). Fresh-data replication (confirmatory): 2/7 literal, both in layer 31, so **confirmed only with the trivial-locality caveat**; every non-final-layer unit fails C4 (§14) |

## 6. Reward hacking / researcher degrees of freedom

The following look like optimisation toward a positive headline rather than toward the preregistered test. All are now disclosed:
1. Criteria were loosened after test results were seen (C2, C4, C5).
2. Holm values were computed but not enforced (C5).
3. An unlogged control refresh flipped one unit's verdict (L26 N3317).
4. High-power controls were run only on the units that had already won.
5. A pooled metric was reported that turns an in-distribution falsification into a confirmation.
6. The comparison unfavourable to natives (correlation-selected SAE steering) was omitted.
7. A post-hoc rule was used to report H2b as falsified, even though the preregistered rule passed. This one cuts against the narrative, but it is still a rule change.

No evidence was found of fabricated numbers. Every audited number traces to a results file, apart from the hand-typed values listed in §4.

## 7. Code vs. standard methods

| Component | Standard reference | Finding |
|---|---|---|
| BatchTopK SAE | [Bussmann et al. 2024](https://arxiv.org/abs/2412.06410) §3.1 (batch-level top-k in training, one global threshold at inference) | Implementation matches; label "JumpReLU" was wrong (fixed) |
| AuxK | [Gao et al. 2024](https://arxiv.org/abs/2406.04093) | Present |
| FVU | total variance: ‖x−x̂‖²/‖x−x̄‖² | Correct formula; mislabelled per-feature (fixed) |
| Permutation p | [Phipson & Smyth 2010](https://doi.org/10.2202/1544-6115.1585) (1+b)/(m+1) | Correct (`h6_replication.permutation_p`, tested) |
| Futility stop | [Besag & Clifford 1991](https://doi.org/10.1093/biomet/78.2.301) p = h/l | Correct; only fires when a pass is impossible |
| Holm | [Holm 1979](https://www.jstor.org/stable/4615733) | Correct (`stats.holm_bonferroni`) |
| Haar Q | [Mezzadri 2007](https://arxiv.org/abs/math-ph/0609050) QR with sign fix | Correct |
| Linearized LN | Tigges et al. 2026 (frozen norm scale, first-order) | Exact in fp32; approximate in bf16 (≤ 0.078) |
| Leiden | [Traag et al. 2019](https://arxiv.org/abs/1810.08473) | Library call (`leidenalg`) |
| Glass's Δ | [Glass 1976](https://doi.org/10.3102/0013189X005010003) | Used as the defined form of "Cohen's d" for n_target = 1 |

## 8. Math checks

- **Ratio-of-means vs. per-trajectory ratios.** The pooled statistic is (Σ_t s_t)/(Σ_t i_t) = Σ_t w_t (s_t/i_t) with w_t = i_t/Σ i. This is a weighted mean of per-trajectory ratios, with weights equal to each trajectory's share of the intact error. TRL's intact NMSE is about 10²–10³× larger than SF's, so its weight is 97.5%.
- **Additive steering is a fixed residual write.** For m = a W_downᵀ + b and a′ = a + ασ e_n, we get m′ = m + ασ W_down[:, n] at every token. C2 therefore compares one decoder column with random columns.
- **RB mean-u_y constraint.** From ∂_x u_x + ∂_y u_y = 0, integrate over a period in x: ∂_y ∫u_y dx = −[u_x]_periodic = 0. So ∫u_y dx is constant in y, and it equals 0 because u_y = 0 at the impermeable walls. The Well's RB is horizontally periodic with walls at the top and bottom ([Ohana et al. 2024](https://arxiv.org/abs/2412.00568)). The model works on z-scored fields, so the check uses the domain-mean normalised u_y offset relative to the true u_y pixel SD.
- **Minimum attainable p.**
  - Original run: Holm over 21 candidates with M=100 gives p ≥ 21/101 = 0.208.
  - Replication, neuron arm: complete enumeration (N=5,119), family of 7 → 7/5,120 = 1.37e-3 > 0.001. This was stated in advance, so only the direction arm (7/7,501 < 0.001) or the Wilcoxon arm (min p = 2⁻¹⁸) can meet the literal threshold.
- **H3c.** With n=4, exactly 1 of the 4! = 24 orderings gives ρ = +1, so the one-sided p is 1/24 = 0.0417.

## 9. Data leakage and provenance

- **Splits.** Trajectory-disjoint. **OK.**
- **TRL pilot screening (M8).** It shaped the shortlisting rule but no unit selection on the reported runs. **Moderate.**
- **H6 selection on test data (C4).** **Severe** for the old verdicts; addressed by the fresh-data replication.
- **Replication isolation.** The four replication files were downloaded only after the addendum was pushed. Loader allow-lists keep them out of every original phase, and they are routed only into `run5_h6_replicate`.
- **Provenance gap (M9).** Closed: the clean re-run from committed code reproduces every stored Run-1 number exactly (§16).
- **Test-vs-train overlap in shear flow (M12).** External to this project: The Well's v1.0 split error means GPhyT probably trained on most of our SF test trajectories. **Moderate** for SF intact errors and SF sparsity ratios; no effect on the trajectory-disjointness of our own splits (0 duplicate groups among 60 trajectories, `results/data_integrity.json`).

## 10. Statistics and power

- **H1.** n = 18 trajectories with dataset-stratified bootstrap CIs (10,000 resamples). The per-population n is small: 6 ID, 3 Euler, 9 TRL.
- **H6 original run.** M = 30–100 controls per unit: under-powered for the literal threshold by construction.
- **H6 replication.** Exact enumeration of 5,119 neurons, 7,500 random directions and m = 1,000 C5 controls per unit. With exact prefix caching, the cost per control falls with depth: about 7 controls/s for L26 and about 1.4 controls/s for L9 on the RTX 5070 Laptop GPU (`logs/run5_h6_replicate*.log`).
- **H4.** 15 pairs; the sign test is underpowered (p=0.151 at 10/15).
- **Seeds.**
  - SAEs: 3 seeds (std reported).
  - Fine-tune: 1 seed originally; seeds 43 and 44 added by `--phase audit_controls`.
  - GPhyT checkpoints are fixed, so there is no model-seed variance.

## 11. Graph crimes (figures)

| Figure | Problem | Fix |
|---|---|---|
| fig1 | Pooled ratios only, no CIs; Complement plotted at K although it retains 100−K% | Title says "pooled ratio-of-means; see fig7"; Complement at x = 100−K; new fig7 shows every trajectory with medians and CIs |
| fig_steering_summary, overview | \|z\|>1.5 labelled "preregistered threshold" | "amended post-hoc threshold" |
| twitter_overview | "OOD \|z\|≤21.9", "H1 confirmed", "BC-aware impulse" | Literal/amended KPIs, synthesis panel generated from results |
| fig6 | Impulse panel shows 1 window per dataset without saying so | Legend says "1 window"; fig9 adds controls |
| fig4 | Implied strict monotone significance | Title gives n=4, exact one-sided p=1/24 |

## 12. Citations (fact-checked against the sources)

- **Cammarata, "Neural Networks Are Already Clean".** Goodfire, Oct 15, 2026 (revised Oct 30). Studies InceptionV1, ConvNeXt, DINOv2, Qwen3-32B and others.
- **Tigges, Kowal, McGrath, Lewis, Cammarata, "Neurons as an Interpretable Basis".** Goodfire, Nov 10, 2026. Main model Qwen3.6-35B-A3B (SwiGLU MoE). Keeps the top-320 of 4,096 routed neurons per layer by absolute activation and mean-ablates the rest; subcircuits via first-order reader attribution and Leiden clustering.
- **The "~88% late-layer SAE near-copy" claim.** Not found in either essay → removed.
- **Other 2026 references** are verified to exist with the listed IDs: Rosenfeld & Sonnewald arXiv:2606.11657; Qi & Earls 2607.01336; PhysSAE 2609.07061; Shabalin & Piotrowski 2610.24521; Korznikov et al. 2602.14111.

## 13. Reproducibility

`uv run python scripts/generate_artifacts.py` regenerates every table, figure and macro from `results/`, and `--phase audit_reanalysis` regenerates every audit statistic. The replication and controls phases are resumable per unit and per control chunk; a Windows file-lock bug in the checkpoint writer was found and fixed with a regression test (commit `f11e92c`). Re-running `--phase audit_reanalysis` on 2026-12-07 reproduced the stored `audit_reanalysis_XL.json` with 0 differences. The published Run-1A verification (21 frozen candidates, M = 100 controls on the top 8) can now be re-run from its stored record with `--phase run1_steer --frozen-from results/run1_steering_verified_XL.json --results-subdir <dir>`; this wiring is unit-tested, but the multi-hour GPU re-run itself was not repeated. The test suite (54 tests on 2026-12-07) and `ruff check --select F` pass.

## 14. Confirmatory H6 replication (addendum §2)

Source: `results/run5_h6_replication_XL.json` (every control draw is in `results/run5_h6_replication/<unit>/`). The generated table is `reports/tables/tab_replication.tex` and the figure is `reports/figures/fig8_h6_replication.png`. Run logs: `logs/run5_h6_replicate_XL_*.log` (three segments because of an OS restart; the final segment took 5.7 h).

**Pre-specified verdict: confirmed only with the trivial-locality caveat.** 2/7 units replicate under the literal rules (L31 N213, L31 N445), both in the final layer. 0/7 replicate under the strict rules, as pre-stated: the random-neuron permutation arm cannot reach Holm p_adj < 0.001 in a family of 7.

| Unit | C1 | C2 | C3 | C4 locality | C5 | Literal |
|---|---|---|---|---|---|---|
| L31 N213 → vel_y | ✓ | ✓ (Wilcoxon reading only) | ✓ | 1.000 (trivial) | ✓ (ablation) | pass |
| L31 N445 → vel_x | ✓ | ✓ | ✓ | 1.000 (trivial) | ✓ (ablation) | pass |
| L26 N3317 → vel_x | ✓ | ✓ | ✓ | **0.559** | ✓ (directional; Holm 0.030) | fail |
| L26 N886 → vorticity | ✓ | ✓ | ✓ | **0.442** | ✗ (ablation wrong sign) | fail |
| L26 N3787 → vorticity | ✓ | ✓ | ✓ | **0.353** | ✗ (wrong sign; patch Holm 0.014) | fail |
| L9 N4765 → temporal_rate | ✓ | ✓ | ✓ | **0.119** | ✓ | fail |
| L9 N1899 → temporal_rate | ✓ | ✓ | ✓ | **0.122** | ✓ | fail |

What this means:
- **Effect strength replicates; locality does not.** All 7 units beat the complete random-neuron null (all 5,119 other neurons of the layer) and 7,500 random directions. Glass's Δ is 7.4–22.6 and Holm-adjusted Wilcoxon p ≤ 1.07e-4. They pass C1 and C3 as well. Every unit outside layer 31 fails C4.
- **L26 N3317 loses its amended pass.** On the original test set its locality was 0.6002, just above the 0.60 threshold. On fresh data it falls to 0.559, below it.
- **Counterfactual patching fails everywhere.** No unit reaches the preregistered Holm p_adj < 0.01. The smallest values are 0.014 (L26 N3787) and 0.042 (L9 N1899). The two layer-31 passes come through the ablation arm (Holm 0.007 and 0.008).
- **Amended validator on fresh data (exploratory, M = 100).** 2/21 pass (L31 N445, L31 N213), plus 3 "broadcast" (L26 N3787, L26 N3317, L27 N792). The published version had 3 + 2.

New audit findings from the replication itself:
- **The futility stop was not decision-neutral for one arm.** The addendum says the Besag–Clifford stop "cannot change any pass decision". That is true for the permutation reading only. For L31 N213's random-neuron arm, 10 of the first 2,750 layer-31 neurons shifted vel_y at least as much as the target (p = 0.004), so the arm stopped. L31 N213 then passes C2 through the Wilcoxon reading: it is above the 95th control percentile on 18/18 trajectories. But that reading and its Glass's Δ (7.4) are computed from the 2,750 controls drawn before the stop, not from all 5,119. They are a random subset in the pre-specified order, so the estimates are unbiased, but this is a deviation from "complete enumeration". The paper and this review now say so.
- **The screen-pool null (addendum §2.5 item 2) was never implemented.** It is reported as not run. It is not reported as skipped for compute.
- **The replication's shear-flow files may not be fresh to GPhyT** (see M12). They are fresh to the unit selection, which is what the replication tests.

Interpretation (causal intervention evidence, existence claim over 7 selected units): the headline neurons are strong, monotone, specific actuators of their observables relative to random unselected neurons and random directions, on trajectories the selection never saw. The preregistered claim that such actuators are *local* holds only in the final layer, where locality is guaranteed by the architecture. The fresh data therefore do not support "native neurons in intermediate layers act as local physics knobs".

## 15. Post-hoc Run-4 controls (addendum §3)

Source: [`results/audit_controls_XL.json`](../../results/audit_controls_XL.json) (`--phase audit_controls`, control seed fixed in `audit_controls.py`), and [`results/run4_recovery_finetune_S.json`](../../results/run4_recovery_finetune_S.json), [`_seed43`](../../results/run4_recovery_finetune_S_seed43.json), [`_seed44`](../../results/run4_recovery_finetune_S_seed44.json). All three controls were added after the original results were known. They are labelled post hoc in the paper (Section 4.8, Figure 9) and in the README.

**Impulse persistence (`L31 N213 → vel_y`, step-1 impulse of 2σ).**

| | RB | SF |
|---|---|---|
| Windows / trajectories | 12 / 4 | 6 / 2 |
| Target sign-aligned retention (step-10 / step-1 shift) | 0.599 (95% trajectory-bootstrap CI 0.568–0.630) | 1.170 (2 clusters: CI not meaningful) |
| 20 residual-norm-matched random-neuron impulses: median (5–95%) | 0.662 (−1.90 to 3.63) | 1.075 (−0.61 to 2.98) |
| Target percentile among controls | 45th | 60th |
| Target step-1 mean \|shift\| / median control's | 46× | 44× |

- **Verdict: the retention is not a property of this neuron.** It sits in the middle of the random-impulse distribution in both datasets.
- **The null is weak.** The controls are matched in residual-stream norm, not in effect. They move `vel_y` about 45× less, so their retention ratios divide two numbers close to zero. That explains their wide spread; the comparison can show "not distinctive" but could not have shown "distinctive".
- **The RB wall constraint is not enforced.** With impermeable walls and incompressible flow, $\int u_y\,dx = 0$ at every height, so the true domain-mean $u_y$ is 0. The impulse's normalised mean-$u_y$ offset is 0.0111 true-$u_y$ RMS at step 1 and 0.0070 at step 10 (median over RB windows), against 0.0012 for the unsteered rollout at step 10. The model lets the forbidden offset decay by about a third in 10 steps but leaves it about 6× above the unsteered level. The original "obeys boundary-condition momentum physics" claim is therefore refuted, not merely untested.
- **SF:** 2 trajectories only. Exact unforced periodic dynamics conserve the streamwise mean (100% retention). The target overshoots it (117%), and so does the control median (108%).

**Pair additivity (30 random same-layer pairs per original pair, 12 ID-test windows, window-bootstrap CIs).**

| Pair | Ratio (95% CI) | Null median ratio (5–95%) | Target interaction percentile in null | Target \|Δa\|+\|Δb\| / null median | Target absolute interaction / null median |
|---|---|---|---|---|---|
| L9 N4765 + N1899 (`temporal_rate`) | 0.945 (0.879–0.997) | 0.249 (−1.23 to 1.73) | 3rd | 67× | 4.33× |
| L26 N886 − N3787 (`vorticity`) | 0.995 (0.974–1.013) | 0.635 (0.22 to 1.51) | 0th | 60× | 0.71× |

- **Verdict: the pairs are close to additive, but the null cannot show they are special.** The random pairs' single-unit shifts are 60–67× smaller, so their normalised ratios are noise-dominated and a low interaction percentile is expected for that reason alone.
- In absolute units, the clock pair's interaction is 4.3× the null median and the vorticity pair's 0.7×.
- The clock pair's ratio CI excludes 1, so it is slightly sub-additive (about 5%).
- Additive steering writes $\alpha\sigma W_{\text{down}}[:, n]$ into the residual stream, so near-additivity is the default expectation for any pair whose downstream map is near-linear at this scale.
- An effect-matched null (random pairs rescaled to the target's step-1 shift) would be the informative control. It was not run, and is listed in §17.

**Fine-tune seeds (`GPhyT-S`, Top-10% mean-ablation, 120 AdamW steps, lr 5e-5).**

| Seed | Post-FT 1-step ratio | Post-FT 10-step ratio | Post-FT dense 1-step ratio |
|---|---|---|---|
| 42 | 4.134 | 6.574 | 2.363 |
| 43 | 4.029 | 5.966 | 2.054 |
| 44 | 4.175 | 6.389 | 2.351 |
| Mean ± SD | 4.112 ± 0.075 | 6.310 ± 0.311 | — |

- **Pre-FT ratios** (22.389 and 102.137) are identical across seeds: the evaluation is deterministic, and the seed changes only the fine-tuning.
- **Verdict:** the about 16× rollout recovery is robust to the fine-tuning seed. It remains one scale, one learning rate, one step budget, and fixed evaluation windows.

**Effect on the paper.**
- The impulse paragraph now states that retention is typical of random impulses and that the RB constraint is violated.
- The pair paragraph states the effect-size mismatch.
- The fine-tune paragraph reports the 3-seed mean ± SD.
- All numbers are `Ctrl*` / `FTSeeds*` macros generated from the files above.
- Figure 9 prints each null's effect-size mismatch in its axis labels.

## 16. Clean Run-1 re-run from committed code (addendum §3; descriptive)

Source: [`results/run1_clean_rerun/`](../../results/run1_clean_rerun/) (`--phase run1_clean --results-subdir run1_clean_rerun`, 2026-12-07 06:39–07:16, plus the R1.6 floor stage 07:19–07:21) and [`consistency_XL.json`](../../results/run1_clean_rerun/consistency_XL.json) (`--phase run1_consistency`). No threshold was set in advance, so the comparison is descriptive.

**Provenance (M9): closed.** Over every numeric leaf that both versions contain:

| File | Numbers compared | Max relative difference | Notes |
|---|---|---|---|
| `run1_sparsity_XL.json` | 2,170 | 0 outside PCA and weak bands | PCA and weak-band thresholds use the Discovery token sample (2,048 → 8,192 tokens), by design. Weak bands: ≤ 0.6% at 1 step, ≤ 24.4% at 10 steps. PCA Top-20% 1-step: 0.960 → 0.953. |
| `run1_rotation_XL.json` | 111 | 0 | |
| `run1_census_XL.json` | 899 | 0 | The `.npz` arrays are byte-identical (SHA-256). |
| `run1_subcircuits_XL.json` | 2,907 | 0 | |
| `run1_eval_recovery_XL.json` | 2,034 | 0 | 960 new raw (unclipped) entries only in the clean file. |

The only key that the original files have and the clean ones lack is `loss_convention`. That key therefore changed no number, and the published Run-1 numbers are reproducible from committed code.

**H1 on the preregistered primary metric (M11a): the falsification holds.** Top-20%, 1-step, per-channel NMSE, per-trajectory ratios (`run1_consistency.h1_per_channel`, same aggregation code as `audit_reanalysis`):

| Reading | Pooled | Median (95% CI) | ID median | ID > 2.0× | TRL median |
|---|---|---|---|---|---|
| All windows | 176.4× | 1.70× (1.68–3.48) | 239.8× | 6/6 | 0.89× |
| Developed windows (t0 > 0) | 2.69× | 2.42× (2.39–2.51) | 76.5× | 6/6 (min 4.0×) | 0.92× |
| \|a\| ranking, developed windows | 25.9× | 4.79× (4.71–8.26) | 705× | 6/6 | 1.66× |

- With all windows, the quiescent RB t0 = 0 windows dominate. Per-channel NMSE divides by a near-zero velocity power (+1e-6), so the pooled per-channel ratio is meaningless there. The developed-window reading is the informative one.
- **M11b, preregistered \|a\| ranking:** it makes sparsification much worse. Field-NMSE Top-20% is 1.914× against 0.970× for \|a − ā\|. Native-vs-Orth-Q under a matched \|·\| ranking was not run.
- **M11d, final-step 10-step NMSE:** Top-10% native gives 22.2×, against 11.1× averaged over all frames. Orth-Q gives 83.0× and PCA 1.32×, so "bounded 10-step error" is not supported.
- **M11e, full-rank PCA:** native beats PCA on 0/18 trajectories at K ≤ 10% and 6/18 at K = 20%, against 7/18 with the rank-2,048 PCA. H2a-vs-PCA fails more clearly.

**M11f, rotation round-trip floor: a bug in the audit's own control, found and fixed.**
- *The bug.* The first clean run stored a K = 100% floor of exactly 1.0, because `intervene_rotated_topk` returns its input unchanged at K = d_mlp. That floor measured nothing. The existing unit test `test_random_orthogonal_matrix_is_exact_and_full_k_rotated_is_identity` passed for the same vacuous reason.
- *The fix.* `force_roundtrip=True` runs the arithmetic at K = d_mlp. A new test (`test_full_k_rotated_round_trip_only_runs_when_forced`, non-orthogonal "basis" 2I) shows the forced path really runs. The floor is now measured in a separate resumable stage (R1.6, `run1_floor_XL.json`).
- *Result.* Pooled ratios are 1.0004 (identity) and 1.0000 (Haar Q) at 1 step, and 1.0012 and 1.0001 at 10 steps. The largest single-trajectory deviation is 1.9% at 1 step (Haar Q). At 10 steps it is 3.8% (identity) and 11.6% (Haar Q), because rollouts amplify rounding.
- *Verdict.* bf16 round-off does not explain native's advantage over random rotations at K ≤ 20%, but it is not negligible for single 10-step trajectories at K = 50%.
- *Lesson.* A control that returns the expected value exactly should be checked for a short-circuit before it is trusted.

## 17. Changes made by this audit (commits on branch `audit/independent-2026-12-06`)

- Preregistration addendum, pushed before any new run or download.
- Per-phase loader allow-list.
- `audit_reanalysis` phase and tests.
- Raw unclipped recovery/damage; SAE relabels; live-latent density matching.
- H6 verdict labels changed to "amended post hoc".
- `run5_h6_replicate` phase with exact prefix caching, complete enumeration, futility stop and checkpoint/resume (plus the Windows lock fix).
- `audit_controls` phase (impulse vs. random neurons, RB constraint, random-pair additivity null, FT seeds).
- Artifact generator: audit macros, scoreboard, fig7/fig8/fig9.
- Paper retitled and rewritten with literal vs. amended verdicts.
- README, docs, site and HF cards corrected.
- 2026-12-07 additions:
  - H3c random-direction control (post hoc). The preregistered Spearman selectivity rises with scale, but random directions rise as well and score higher at every scale.
  - LaTeX-safe p-values and glossary.
  - README and Hugging Face card result blocks generated from the same rows and macros as the paper. Both HF cards were re-uploaded with the corrected verdicts and the BatchTopK label.
  - Website: a literal-vs-published scoreboard panel, the literal H6 count in the KPI row, and the demoted thesis removed from the intro.
  - Dated audit notes in every per-run `learnings.md`.
  - A synthetic end-to-end test of the replication table, macros and figure (written before any replication result was read). Figure 8 now uses log axes.
  - Deterministic gzip output for the site.
  - Shear-flow data provenance (M12): limitation added everywhere, plus `--phase data_integrity` (duplicate-trajectory fingerprints, with a unit test). The shear-flow impulse reading was corrected: canonical `vel_y` is the streamwise velocity there, and exact physics predicts 100%.
  - Post-hoc Run-4 controls written up (§15): paper §4.8 interpretation, a corrected Figure 9 caption, effect-size notes in the figure's tick labels, and a README controls table generated from the paper's macros.
  - Clean Run-1 re-run (§16): `--phase run1_clean --results-subdir run1_clean_rerun` plus `--phase run1_consistency`. The consistency phase compares every shared number leaf by leaf, hashes the census `.npz`, and computes H1 on the preregistered per-channel NMSE (all windows and developed windows), the |a| ranking, final-step 10-step ratios and native-vs-full-rank-PCA wins. Paper §4.4 paragraph, README "Clean Re-run of Run 1" block and macros are generated from `consistency_XL.json`.
  - Bug in the audit's own floor control fixed (`force_roundtrip`, new test, resumable stage R1.6 writing `run1_floor_XL.json`).
  - Table 4 caption now states that the "Recov. Med" column is zero-filled and that the rotation p-values sit at the permutation minimum 1/(n_null + 1).
  - Final plan check: `--frozen-from` wires the stored Run-1A shortlist back into `run1_steer` (plan Step 2; unit-tested). Figure 1 gained 95% paired trajectory-bootstrap error bars (`audit_reanalysis.pooled_ratio_ci`). The docs now name the real allow-lists (`files` / `replication_files` of `CURATED_WELL_DATASETS`) instead of the planned `STUDY_FILES` / `REPLICATION_FILES`.

## 18. Remaining limitations and requested follow-ups

1. ~~Re-run `--phase run1_clean`~~ done (§16). Still open: a native-vs-rotated comparison with both bases ranked by \|·\| (the preregistered ranking), and clean re-runs of Runs 1A, 2, 3 and 4.
2. Train properly sized SAEs (≥10⁷ tokens) and run H4(ii).
3. Re-run Run 3 with live-latent density matching.
4. Test the "distributed readout vs. sparse actuation" idea directly: compare screened native neurons with screened non-native directions (PCA components, SAE decoder directions) under the same selection, on fresh data.
5. Replace the H3a census test with a held-out, per-neuron test.
6. Re-run the shear-flow evaluations on The Well's corrected v2.0 split, and check the v1.0 test trajectories against the v1.0 training split to measure the actual overlap.
7. Re-run the impulse and pair-additivity controls with effect-matched nulls (random units rescaled to the target's step-1 shift) so that their ratios are not noise-dominated, and on more shear-flow trajectories (only 2 here).
8. Run the planned H6 "screen-pool" null (random neurons drawn from the top-1% screen for the same observable), which was preregistered as exploratory but not run.
