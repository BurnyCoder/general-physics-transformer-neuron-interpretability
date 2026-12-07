# Research Progress Log

**Last Updated:** 2026-12-07 01:50 (local time, as in the logs)
**Status:** Independent audit (2026-12-06) about **80% done**. Re-analysis, deviation log, corrected code, paper rewrite, README/docs/summary rewrite and review are done; the **confirmatory H6 replication is running on the GPU** (unit 6 of 7). Remaining after it: the post-hoc Run-4 controls, the clean Run-1 re-run, the replication write-up, and the GitHub/Hugging Face release.

---

## Now running

| Run | What it does | How it differs from earlier runs | Progress | Expected finish |
| :--- | :--- | :--- | :--- | :--- |
| **Run 5: confirmatory H6 replication** (`--phase run5_h6_replicate`) | Re-tests the 7 headline neurons on 18 fresh trajectories (RB Ra 1e8/1e9, SF Re 5e4/1e5) with all five preregistered criteria, 5,119 random neurons + 7,500 random directions + 1,000 C5 controls per unit, Holm over 7 | Fresh data (never loaded before); literal criteria; ~50–75× more controls than Experiment 1A; no selection on the test data | L31 N213, L31 N445, L26 N3317, L26 N886, L26 N3787 done; L9 N4765 in progress (01:48). Restarted once after an OS reboot and resumed from checkpoints | The layer-9 units run at ~2.0 controls/s (≈ 1.9 h each) → both done ≈ 05:30 on 2026-12-07, then the exploratory M = 100 re-run of all 21 candidates (≈ 1 h, ≈ 06:30) |

Interim log counts (not verdicts): L31 N213 random-neuron arm futility-stopped (10 exceedances in 2,750), 0/7,500 directions; L31 N445 9/5,119 neurons, 0/7,500 directions; L26 N3317 0/5,119 and 0/7,500; L26 N886 1/5,119 and 0/7,500; L26 N3787 6/5,119 and 0/7,500.

Also done on 2026-12-07 while the replication runs (CPU only): H3c random-direction control, site scoreboard panel, generated and re-uploaded Hugging Face cards, audit notes in every per-run `learnings.md`, a synthetic end-to-end test of the replication artifacts, and a **data-provenance finding**: the Hugging Face `shear_flow` copy is v1.0, whose card says about 80% of test trajectories are exact copies of training trajectories, so GPhyT probably trained on most of our shear-flow test trajectories (limitation added everywhere; `--phase data_integrity` finds 0 duplicates among our own 60 trajectories). `run1_clean` now writes to `results/run1_clean_rerun/` so the original files stay intact for comparison.

## Done in the audit (2026-12-06 → 07)

1. **Preregistration addendum** committed before any new GPU run and before the replication data were downloaded ([`preregistration-addendum-2026-12-06.md`](preregistration-addendum-2026-12-06.md)).
2. **Per-phase data allow-lists** (`STUDY_FILES`, `REPLICATION_FILES`) so new downloads cannot change the original splits.
3. **Offline literal re-analysis** of every hypothesis (`--phase audit_reanalysis` → `results/audit_reanalysis_XL.json`).
4. **Code fixes**: raw (unclipped) recovery and damage stored; SAE relabelled BatchTopK (global threshold) with total-variance FVU and live-latent density matching; literal and amended H6 flags; per-channel NMSE, |a| ranking and identity-rotation control added to the `run1_clean` code path; Windows-safe checkpointing.
5. **Artifacts**: audit macros, literal-vs-amended scoreboard (paper Table 7 and a generated README block), Figure 7 (H1 aggregation), replication table and Figure 8 wired to appear when the replication JSON exists, LaTeX-safe p-values and glossary.
6. **Paper** retitled and rewritten with calibrated claims, a 19-item deviation log, and new references (Besag & Clifford 1991, Glass 1976, Rajamanoharan et al. 2024, Loshchilov & Hutter 2019). Builds with 0 errors (35 pages).
7. **README, summary, docs, experiment reports, learnings, site text** corrected (no "H6 confirmed", "100% isolated", "JumpReLU", unsourced 96% lens alignment).
8. **Review**: [`reviews/independent-audit-2026-12-06.md`](reviews/independent-audit-2026-12-06.md).
9. **Tests**: 38 passing; `ruff --select F` clean.

## Results so far (literal preregistered verdicts)

- **Positive:** native basis beats random rotations and random subsets (18/18, Holm p = 2.67e-5); H2b passes its preregistered p-value rule (weakly); H3c trend positive over 4 scales (one-sided p = 0.0417).
- **Negative:** H1 falsified in-distribution (ID median 68.4×); native does not beat PCA (7/18); H3a, H3b, H5 falsified; H4 inconclusive (SAEs undertrained); H6 0/21 in the original run.
- **Pending:** whether any of the 7 headline neurons passes all five preregistered criteria on fresh data.

## Not done yet / planned (in order)

1. Finish Run 5 and the exploratory 21-candidate re-run (above).
2. `--phase audit_controls` (≈ 0.5–1 h GPU): impulse vs. norm-matched random-neuron impulses on more RB/SF trajectories and developed $t_0$, the RB $\int u_y\,dx$ constraint, a random-pair additivity null, fine-tune seeds 43/44.
3. `--phase run1_clean --results-subdir run1_clean_rerun` (≈ 1–1.5 h GPU): re-run Run 1 from committed code into a separate folder, compare with the original files, and save per-channel NMSE.
4. Regenerate artifacts; write the replication and controls paragraphs in the paper and review (macros only).
5. Commit in functional units, push, PR + merge; upload results and corrected cards to Hugging Face.

Total remaining: ≈ 10–12 h, almost all of it unattended GPU time.

---

## Earlier history (2026-12-05 self-audit; superseded where the 2026-12-06 audit disagrees)

1. **4th dataset (`b6cbae7`)**: downloaded `euler_multi_quadrants_openBC` (`chunk_40`, 5.05 GB, 10 trajectories) with velocity recovery $\mathbf{u} = \mathbf{m}/\rho$ (`3.4×` lower NMSE than raw momentum).
2. **Statistical fixes (`b6cbae7`, `0e8ba65`)** across `src/gphyt_interp/`, `scripts/generate_artifacts.py`, `site/`, `docs/` and the reviews.
3. **Re-execution**: Run 0 (persistence ratios `0.051× / 0.203× / 0.107× / 0.876×`); Run 1A-v2 (21 frozen candidates, M = 100 on the top 8, reported as "H6 confirmed" under amended criteria); Run 1B-v2 and Run 2-v2 ($N_{\text{test}} = 18$, PCA rollouts, `n_null=1000` rotation null, census, `rand20` subcircuits); Run 3-v2 (12 BatchTopK SAEs at 32,768 tokens / 1,200 steps; reported as "JumpReLU", corrected 2026-12-06); Run 4-v2 (GELU sign split `1.181×` vs. `90.77×`, pair additivity `0.945` / `0.995`, impulse RB `58.2%` vs. SF `117.0%`, `GPhyT-S` FT `102.14× → 6.57×`).
4. **Release**: artifacts regenerated, 22-page paper, [`reviews/independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md), PR merged, results and v2 SAEs on Hugging Face.
