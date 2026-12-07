---
license: mit
task_categories:
  - other
tags:
  - mechanistic-interpretability
  - physics-foundation-model
  - gphyt
  - neuron-interpretability
  - causal-steering
  - fluid-dynamics
  - sparse-autoencoders
  - preregistration
pretty_name: GPhyT-XL Native-Neuron Interpretability — Results and Preregistered Audit
---

# GPhyT-XL Native-Neuron Interpretability: Results and Preregistered Audit

Raw results, neuron-atlas arrays, steering rollouts, figures, tables and the paper for a preregistered test of whether the native MLP neurons of the General Physics Transformer **GPhyT-XL** (795.81M parameters, 32 dense-GELU layers; [Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805)) are an "already clean" basis, as Goodfire's essays argue for language and vision models.

> **Status (2026-12-07).** The first version of this card (2026-12-05) reported H1, H3c and H6 as confirmed. It also quoted "4 neurons pass all five H6 criteria", "95.8% momentum conservation" and a "0.386× rollout". An independent audit on 2026-12-06 re-evaluated every hypothesis against the literal preregistered rule. Those three numbers were startup artifacts or used post-hoc criteria. The table below is the current scoreboard, generated from `results/audit_reanalysis_XL.json` by `scripts/generate_artifacts.py`. A confirmatory replication of the seven headline neurons on 18 fresh trajectories finished on 2026-12-07; its table is below. Post-hoc controls for Run 4 and a clean re-run of Run 1 from committed code (which reproduces the stored Run-1 files exactly) are in `results/audit_controls_XL.json` and `results/run1_clean_rerun/`.

## Verdict scoreboard (literal preregistration vs. as first published)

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

## Confirmatory H6 replication on fresh trajectories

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

## Known data caveat

All shear-flow files used here (study and replication) come from the Hugging Face copy of The Well's `shear_flow`. That copy is v1.0, and [its card](https://huggingface.co/datasets/polymathic-ai/shear_flow) warns that about 80% of its validation and test trajectories are exact copies of training trajectories. GPhyT was trained on `shear_flow`, so it probably saw most of the shear-flow test trajectories used here. Intact shear-flow errors may therefore be optimistic, and shear-flow sparsity ratios inflated. The project's own Discovery/Validation/Test splits contain no duplicate trajectory (`results/data_integrity.json`). The Rayleigh–Bénard, TRL and Euler cards carry no such warning.

## Contents

- `reports/paper.pdf`, `reports/paper.tex`: the audited paper (all numbers are generated LaTeX macros).
- `reports/summary.md`, `reports/tables/generated_tables.md`: summary and every generated table.
- `reports/reviews/independent-audit-2026-12-06.md`: the independent audit (supersedes `reports/reviews/final-audit.md` and `independent-scientific-audit-2026-12-05.md`, kept for history).
- `reports/preregistration.md`, `reports/preregistration-addendum-2026-12-06.md`: the original preregistration and the audit addendum, which was committed before any new GPU run.
- `reports/figures/`: architecture diagram and whole-paper overview.
- `results/audit_reanalysis_XL.json`: the literal re-analysis of every hypothesis.
- `results/*.json`, `results/*.npz`: raw outputs of Run 0, Experiments 1A/1B, Run 2 (`S/M/L/XL`), Run 3 (SAEs, probes), Run 4 (ablations, recovery fine-tune), the 163,840-neuron census, and 12-step steering rollouts.
- `steering_sweeps/`: dose-response sweeps behind the interactive atlas.

## Links

- Code: [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)
- Interactive atlas: [burnycoder.github.io/general-physics-transformer-neuron-interpretability](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/)
- SAE baseline: [BurnyCoder/gphyt-xl-batchtopk-saes](https://huggingface.co/BurnyCoder/gphyt-xl-batchtopk-saes)
- Collection: [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)
- Author: Libor "Burny" Burian (Hypercurious Lab)
