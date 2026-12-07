# Research Progress Log

**Last Updated:** 2026-12-07 08:55 (local time, as in the logs)
**Status:** Independent audit (2026-12-06) **complete**. All GPU runs are finished and written up; merged into `main` via [PR #15](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/pull/15) (2026-12-07 07:41); GitHub Pages redeployed; results, paper, review and dataset card uploaded ([HF dataset commit 5ce63ca](https://huggingface.co/datasets/BurnyCoder/gphyt-xl-neuron-atlas/commit/5ce63ca5f96efcaa23a864737fb51b5bd67ceaca)). Follow-up research, not part of this audit, is listed in [review §18](reviews/independent-audit-2026-12-06.md).

---

## Now running

Nothing. No GPU job is planned for this audit.

## Just finished: clean Run-1 re-run (2026-12-07 06:39 → 07:16, plus the R1.6 floor stage 07:19 → 07:21)

**Descriptive; no threshold set in advance.** Full tables: [review §16](reviews/independent-audit-2026-12-06.md); paper §4.4 "Clean re-run"; README "Clean Re-run of Run 1".
- **Provenance closed.** Every stored Run-1 number reproduces exactly from committed code: 0 relative difference over 8,121 shared numbers, apart from PCA and the weak bands (8,192 instead of 2,048 Discovery tokens, by design). Census arrays are byte-identical.
- **H1 on the preregistered per-channel NMSE** (developed windows): pooled 2.69×, ID median 76.5×, 6/6 ID trajectories above 2.0×. H1 stays falsified in-distribution.
- **|a| ranking (preregistered):** worse than |a − ā| (Top-20% pooled 1.914× vs 0.970×).
- **Full-rank PCA:** beats native on 18/18 trajectories at K ≤ 10% and 12/18 at 20%.
- **Final-step 10-step Top-10%:** 22.2× (11.1× averaged over frames).
- **Negative finding about the audit itself.** Its first round-trip floor was exactly 1 because the hook short-circuits at K = d_mlp. It was fixed (`force_roundtrip`, with a test) and re-measured: ≈ 1.000 pooled, up to 11.6% on one 10-step trajectory.

## Earlier: post-hoc Run-4 controls (2026-12-07 06:27 → 06:36)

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
2. **Per-phase data allow-lists** (the `files` / `replication_files` lists of `CURATED_WELL_DATASETS` in `config.py`) so new downloads cannot change the original splits.
3. **Offline literal re-analysis** of every hypothesis (`--phase audit_reanalysis` → `results/audit_reanalysis_XL.json`).
4. **Code fixes**: raw (unclipped) recovery and damage stored; SAE relabelled BatchTopK (global threshold) with total-variance FVU and live-latent density matching; literal and amended H6 flags; per-channel NMSE, |a| ranking and identity-rotation control added to the `run1_clean` code path; Windows-safe checkpointing.
5. **Artifacts**: audit macros, literal-vs-amended scoreboard (paper Table 7 and a generated README block), Figure 7 (H1 aggregation), replication table and Figure 8 wired to appear when the replication JSON exists, LaTeX-safe p-values and glossary.
6. **Paper** retitled and rewritten with calibrated claims, a 19-item deviation log, and new references (Besag & Clifford 1991, Glass 1976, Rajamanoharan et al. 2024, Loshchilov & Hutter 2019). Builds with 0 errors (40 pages as of 2026-12-07).
7. **README, summary, docs, experiment reports, learnings, site text** corrected (no "H6 confirmed", "100% isolated", "JumpReLU", unsourced 96% lens alignment).
8. **Review**: [`reviews/independent-audit-2026-12-06.md`](reviews/independent-audit-2026-12-06.md).
9. **Tests**: all passing; `ruff --select F` clean.
10. **Post-hoc Run-4 controls** written up (paper §4.8, Figure 9 with effect-size labels, review §15, README generated table).
11. **Clean Run-1 re-run** written up (paper §4.4, review §16, README generated block); the bug in the audit's own floor control is fixed and documented.
12. **Final checks (07:30–07:37):** stale "running"/"queued" statuses fixed in the README run matrix, the HF dataset card and the site intro; a rounding error in the developed-window CI (2.52 → 2.51, from `consistency_XL.json`) fixed in the review and summary; Table 4's caption now flags the zero-filled recovery column.
13. **Plan completeness check (2026-12-07 08:00–08:55):** every plan item was checked against the code and results. Three gaps were closed: (a) `--frozen-from` now feeds the stored Run-1A shortlist (21 candidates, M = 100 on the top 8) back into `run1_steer`, unit-tested but not re-run on the GPU; (b) Figure 1 gained 95% paired trajectory-bootstrap error bars; (c) the docs named allow-lists (`STUDY_FILES` / `REPLICATION_FILES`) that do not exist in the code; they now name the real `files` / `replication_files` lists of `CURATED_WELL_DATASETS`. Re-running `--phase audit_reanalysis` reproduced its stored JSON with 0 differences; 54 tests pass.

## Results so far (literal preregistered verdicts)

- **Positive:** native basis beats random rotations and random subsets (18/18, Holm p = 2.67e-5); H2b passes its preregistered p-value rule (weakly); H3c trend positive over 4 scales (one-sided p = 0.0417).
- **Negative:** H1 falsified in-distribution (ID median 68.4×); native does not beat PCA (7/18); H3a, H3b, H5 falsified; H4 inconclusive (SAEs undertrained); H6 0/21 in the original run.
- **Confirmatory (fresh data):** H6 confirmed only with the trivial-locality caveat (2/7, both in layer 31); all 7 units are strong actuators relative to random controls, but none outside layer 31 is local.

## Not done yet / planned (in order)

1. ~~Run 5 replication.~~ ~~Run-4 controls.~~ ~~Clean Run-1 re-run and consistency comparison.~~ Done.
2. ~~Final checks: full `pytest`, `ruff`, pdflatex, stale-claims grep.~~ Done; the site was checked in the browser at 375 px and on the live GitHub Pages deploy.
3. ~~Push, PR + merge into `main`; upload results and cards to Hugging Face.~~ Done: [PR #15](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/pull/15), [HF dataset commit 5ce63ca](https://huggingface.co/datasets/BurnyCoder/gphyt-xl-neuron-atlas/commit/5ce63ca5f96efcaa23a864737fb51b5bd67ceaca).

Nothing remains for this audit. Follow-up research (not part of this audit) is listed in [review §18](reviews/independent-audit-2026-12-06.md).

---

## Earlier history (2026-12-05 self-audit; superseded where the 2026-12-06 audit disagrees)

1. **4th dataset (`b6cbae7`)**: downloaded `euler_multi_quadrants_openBC` (`chunk_40`, 5.05 GB, 10 trajectories) with velocity recovery $\mathbf{u} = \mathbf{m}/\rho$ (`3.4×` lower NMSE than raw momentum).
2. **Statistical fixes (`b6cbae7`, `0e8ba65`)** across `src/gphyt_interp/`, `scripts/generate_artifacts.py`, `site/`, `docs/` and the reviews.
3. **Re-execution**: Run 0 (persistence ratios `0.051× / 0.203× / 0.107× / 0.876×`); Run 1A-v2 (21 frozen candidates, M = 100 on the top 8, reported as "H6 confirmed" under amended criteria); Run 1B-v2 and Run 2-v2 ($N_{\text{test}} = 18$, PCA rollouts, `n_null=1000` rotation null, census, `rand20` subcircuits); Run 3-v2 (12 BatchTopK SAEs at 32,768 tokens / 1,200 steps; reported as "JumpReLU", corrected 2026-12-06); Run 4-v2 (GELU sign split `1.181×` vs. `90.77×`, pair additivity `0.945` / `0.995`, impulse RB `58.2%` vs. SF `117.0%`, `GPhyT-S` FT `102.14× → 6.57×`).
4. **Release**: artifacts regenerated, 22-page paper, [`reviews/independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md), PR merged, results and v2 SAEs on Hugging Face.
