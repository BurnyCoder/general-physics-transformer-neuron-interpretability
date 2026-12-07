# Research Progress Log

**Last Updated:** 2026-12-07 06:50 (local time, as in the logs)
**Status:** Independent audit (2026-12-06) about **92% done**. The **confirmatory H6 replication** and the **post-hoc Run-4 controls** are complete and written up. The **clean Run-1 re-run is running on the GPU**. Remaining after it: the old-vs-new consistency comparison and its write-up, the final checks, and the GitHub/Hugging Face release.

---

## Now running

| Run | What it does | How it differs from earlier runs | Expected finish |
| :--- | :--- | :--- | :--- |
| **Clean Run-1 re-run** (`--phase run1_clean --results-subdir run1_clean_rerun`, started 2026-12-07 06:39) | Re-runs Run 1 (sparsity sweep, Cayley rotation, census, subcircuits) from committed code into `results/run1_clean_rerun/`. Stage-level resume: an interrupted run skips the stages it already finished. | The original Run-1 files contain a key no committed code writes. The re-run also saves the preregistered per-channel NMSE, the \|a\| ranking, final-step 10-step NMSE, an identity / Haar K = 100% round-trip floor, and fits PCA on 8,192 tokens (was 2,048). | ≈ 08:00–08:30 |

## Just finished: post-hoc Run-4 controls (2026-12-07 06:27 → 06:36)

**Not preregistered; labelled post hoc everywhere.** Full tables: [review §15](reviews/independent-audit-2026-12-06.md); paper §4.8 and Figure 9; README "Post-hoc Run-4 Controls".
- **Impulse retention of `L31 N213` is not neuron-specific.** RB 0.60 (45th percentile of 20 norm-matched random-neuron impulses); SF 1.17 (60th percentile; only 2 trajectories).
- **The RB wall constraint is not enforced.** The forbidden mean-u_y offset is 0.011 → 0.007 true-u_y RMS over 10 steps, against 0.001 unsteered.
- **Pair additivity is near 1** (0.945, slightly sub-additive; 0.995). The random-pair null is 60–67× weaker in effect, so it cannot show the pairs are special.
- **Fine-tune seeds 42/43/44:** 10-step ratio 6.31 ± 0.31 (from 102.14), so the recovery is robust to the seed.
- **Negative lesson:** a norm-matched null is not an effect-matched null; see `run4_ablations/learnings.md` item 4.

## Earlier: Run 5, confirmatory H6 replication (2026-12-06 18:01 → 2026-12-07 06:03, three segments)

**Pre-specified verdict: confirmed only with the trivial-locality caveat.**
- **What replicates:** 2/7 headline units under the literal rules (`L31 N213`, `L31 N445`), both in the final layer. 0/7 under the strict rules, as stated in advance.
- **What passes everywhere:** all 7 units pass C1–C3 (Glass's Δ 7.4–22.6 against the complete random-neuron null).
- **What fails:** every unit outside layer 31 fails locality (C4: 0.559, 0.442, 0.353, 0.119, 0.122), and patching reaches Holm p_adj < 0.01 for no unit.
- **Exploratory:** the amended validator passes 2/21 on fresh data, plus 3 "broadcast".
- **New deviation found:** `L31 N213`'s random-neuron arm hit the futility stop, so its C2 pass rests on the Wilcoxon reading computed from 2,750 rather than 5,119 controls.

Write-up: paper §4.3, [review §14](reviews/independent-audit-2026-12-06.md), [`run5_h6_replication/experiment.md`](experiments/run5_h6_replication/experiment.md).

## Done in the audit (2026-12-06 → 07)

1. **Preregistration addendum** committed before any new GPU run and before the replication data were downloaded ([`preregistration-addendum-2026-12-06.md`](preregistration-addendum-2026-12-06.md)).
2. **Per-phase data allow-lists** (`STUDY_FILES`, `REPLICATION_FILES`) so new downloads cannot change the original splits.
3. **Offline literal re-analysis** of every hypothesis (`--phase audit_reanalysis` → `results/audit_reanalysis_XL.json`).
4. **Code fixes**: raw (unclipped) recovery and damage stored; SAE relabelled BatchTopK (global threshold) with total-variance FVU and live-latent density matching; literal and amended H6 flags; per-channel NMSE, |a| ranking and identity-rotation control added to the `run1_clean` code path; Windows-safe checkpointing.
5. **Artifacts**: audit macros, literal-vs-amended scoreboard (paper Table 7 and a generated README block), Figure 7 (H1 aggregation), replication table and Figure 8 wired to appear when the replication JSON exists, LaTeX-safe p-values and glossary.
6. **Paper** retitled and rewritten with calibrated claims, a 19-item deviation log, and new references (Besag & Clifford 1991, Glass 1976, Rajamanoharan et al. 2024, Loshchilov & Hutter 2019). Builds with 0 errors (35 pages).
7. **README, summary, docs, experiment reports, learnings, site text** corrected (no "H6 confirmed", "100% isolated", "JumpReLU", unsourced 96% lens alignment).
8. **Review**: [`reviews/independent-audit-2026-12-06.md`](reviews/independent-audit-2026-12-06.md).
9. **Tests**: all passing; `ruff --select F` clean.
10. **Post-hoc Run-4 controls** written up (paper §4.8, Figure 9 with effect-size labels, review §15, README generated table).

## Results so far (literal preregistered verdicts)

- **Positive:** native basis beats random rotations and random subsets (18/18, Holm p = 2.67e-5); H2b passes its preregistered p-value rule (weakly); H3c trend positive over 4 scales (one-sided p = 0.0417).
- **Negative:** H1 falsified in-distribution (ID median 68.4×); native does not beat PCA (7/18); H3a, H3b, H5 falsified; H4 inconclusive (SAEs undertrained); H6 0/21 in the original run.
- **Confirmatory (fresh data):** H6 confirmed only with the trivial-locality caveat (2/7, both in layer 31); all 7 units are strong actuators relative to random controls, but none outside layer 31 is local.

## Not done yet / planned (in order)

1. ~~Finish Run 5 and the exploratory 21-candidate re-run.~~ Done.
2. ~~`--phase audit_controls`.~~ Done (06:36) and written up.
3. `--phase run1_clean --results-subdir run1_clean_rerun` (running since 06:39, ≈ 1.5 h GPU), then `--phase run1_consistency` (CPU, seconds): compare the re-run with the original files and report per-channel NMSE.
4. Regenerate artifacts; write the provenance and metric paragraphs in the paper and review (macros only).
5. Final checks (tests, lint, LaTeX, site, stale-claims grep); commit in functional units, push, PR + merge; upload results and corrected cards to Hugging Face.

Total remaining: ≈ 2–2.5 h, most of it unattended GPU time.

---

## Earlier history (2026-12-05 self-audit; superseded where the 2026-12-06 audit disagrees)

1. **4th dataset (`b6cbae7`)**: downloaded `euler_multi_quadrants_openBC` (`chunk_40`, 5.05 GB, 10 trajectories) with velocity recovery $\mathbf{u} = \mathbf{m}/\rho$ (`3.4×` lower NMSE than raw momentum).
2. **Statistical fixes (`b6cbae7`, `0e8ba65`)** across `src/gphyt_interp/`, `scripts/generate_artifacts.py`, `site/`, `docs/` and the reviews.
3. **Re-execution**: Run 0 (persistence ratios `0.051× / 0.203× / 0.107× / 0.876×`); Run 1A-v2 (21 frozen candidates, M = 100 on the top 8, reported as "H6 confirmed" under amended criteria); Run 1B-v2 and Run 2-v2 ($N_{\text{test}} = 18$, PCA rollouts, `n_null=1000` rotation null, census, `rand20` subcircuits); Run 3-v2 (12 BatchTopK SAEs at 32,768 tokens / 1,200 steps; reported as "JumpReLU", corrected 2026-12-06); Run 4-v2 (GELU sign split `1.181×` vs. `90.77×`, pair additivity `0.945` / `0.995`, impulse RB `58.2%` vs. SF `117.0%`, `GPhyT-S` FT `102.14× → 6.57×`).
4. **Release**: artifacts regenerated, 22-page paper, [`reviews/independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md), PR merged, results and v2 SAEs on Hugging Face.
