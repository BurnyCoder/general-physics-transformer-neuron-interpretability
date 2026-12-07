# Project Master Plan

**Last Updated:** 2026-12-07 07:45 (independent audit of 2026-12-06 complete)  
**Status:** Stages 0–5 complete; Stage 6 (independent audit + confirmatory H6 replication) complete; all audit GPU runs are complete and written up (H6 confirmed only with the trivial-locality caveat; Run 1 reproduces exactly from committed code), see [`progress.md`](progress.md).  
**Repository:** [BurnyCoder/general-physics-transformer-neuron-interpretability](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability)  
**Interactive Atlas:** [GitHub Pages](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/)  
**Hugging Face Collection:** [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

---

## Objective

Test Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) hypotheses on the **General Physics Transformer (GPhyT)** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805))—locking **`GPhyT-XL` (`bfloat16`, 795.81M params, 2.334 GB peak VRAM)** as Main Model alongside cross-scale analysis (`S/M/L/XL`) across all 4 preregistered Well domains (42 held-out trajectories; `turbulent_radiative_layer_2D` absent from GPhyT training and kept out of Discovery/Validation/PCA/SAE training, but screened in an exploratory pilot)—and discover & causally validate steerable native MLP neurons.

---

## Phased Execution Plan (Final Audited Status)

| Stage | Description | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Repo, `uv` Python 3.12 CUDA 12.8 environment, `D:\AI\gphyt-interp\` storage, vendored GPhyT code, GitHub repo, HF collection | `pyproject.toml`, `.env.example`, `third_party/General-Physics-Transformer/` | **Done (PR #1)** |
| **Stage 1** | Literature review, SoTA review, locked preregistration (`H1–H6`), planned run matrix, initial `README.md` & `docs/` — pushed before results | `reports/{literature-review,state-of-the-art-review,preregistration,planned-runs}.md`, `docs/architecture.md` | **Done (PR #2)** |
| **Stage 2** | Modular interpretability & steering engine (`src/gphyt_interp/`), CLI (`scripts/run_pipeline.py`), dashboard, artifact generator (`scripts/generate_artifacts.py`), TDD suite | `src/gphyt_interp/*.py`, `tests/test_*.py` | **Done (PRs #3–#4)** |
| **Stages 3–4 (Initial Execution)** | Initial Run 0, Exp 1A, Exp 1B, Run 2, Run 3, Run 4, initial paper, site, and HF archival | PRs #5–#11 (pre-audit baseline archived for Before-vs-After comparison) | **Done (PRs #5–#11)** |
| **Stage 5 (2026-12-05 Self-Audit & Remediation; superseded where Stage 6 disagrees)** | The 2026-12-05 self-audit listed 21 methodological, leakage, statistical, physics, SAE, and citation defects. Downloaded 4th preregistered Well dataset (`euler_multi_quadrants_openBC` with $\mathbf{u}=\mathbf{m}/\rho$); excluded TRL from Discovery/Validation/PCA/SAE training; expanded tests to `17/17`; re-executed Run 0, Run 1A-v2 (`M=100` controls, Shapiro–Wilk, `m=25` signed C5), Run 1B-v2 ($N=18$, real midpoint PCA rollout, `n_null=1000` $SO(d)$, Spearman/purity, unbiased `rand20` MWU + post-GELU random Jacobian), Run 2-v2 (`S–XL`), Run 3-v2 (12 BatchTopK SAEs (global threshold; first labelled JumpReLU) @ `32,768` tokens / `1,200` steps + sparsity-matched selectivity + gradient H2H steering + 12-obs probes), and Run 4-v2 (matched Add/Clamp, dual wall-BC vs. periodic-BC impulse, reproducible `GPhyT-S` R4.2 FT); rebuilt all figures, tables, macros, `site/`, `paper.pdf`, docs, and audit report; synced GitHub & HF. Stage 6 found that this stage still reported H1/H6 as confirmed under post-hoc rules | [`independent-scientific-audit-2026-12-05.md`](reviews/independent-scientific-audit-2026-12-05.md), refreshed `results/*.json`, `reports/paper.pdf`, `README.md`, `site/`, HF v2 SAEs | **Done (Final Audit PR)** |
| **Stage 6 (Independent Audit, 2026-12-06)** | Re-evaluated every hypothesis against the literal preregistered rule; found post-hoc criteria changes (H6), an OOD-dominated aggregation (H1), a post-hoc falsification rule (H2b), a zero-fill artifact (H5), mislabelled and undertrained SAEs (H4), unpinned data and a provenance gap. Wrote a preregistration addendum before any new run; added per-phase data allow-lists, literal/amended flags, raw recovery storage, corrected SAE labels; retitled and rewrote the paper, README, summary, docs and site text; ran a confirmatory H6 replication on 18 fresh trajectories, post-hoc Run-4 controls and a clean Run-1 re-run | [`independent-audit-2026-12-06.md`](reviews/independent-audit-2026-12-06.md), [`preregistration-addendum-2026-12-06.md`](preregistration-addendum-2026-12-06.md), `results/audit_reanalysis_XL.json`, `results/run5_h6_replication/`, `results/audit_controls_XL.json`, `results/run1_clean_rerun/` | **Done ([PR #15](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/pull/15))** |

## Remaining Work (in order)

1. ~~Finish the confirmatory H6 replication (`--phase run5_h6_replicate`) and the exploratory re-run of all 21 candidates.~~ Done 2026-12-07 06:03: 2/7 literal (layer 31 only), 0/7 strict.
2. ~~Post-hoc Run-4 controls (`--phase audit_controls`).~~ Done 2026-12-07 06:36: impulse retention not neuron-specific, RB wall constraint not enforced, pair nulls effect-mismatched, fine-tune robust over 3 seeds.
3. ~~Clean Run-1 re-run from committed code and `--phase run1_consistency`.~~ Done 2026-12-07 07:21: every stored number reproduces exactly; H1 stays falsified on the per-channel metric; the round-trip floor bug was found and fixed.
4. ~~Write the clean re-run comparison into the paper, review, README and experiment reports.~~ Done.
5. ~~Commit, push, PR + merge; upload results and corrected model/dataset cards to Hugging Face.~~ Done 2026-12-07: [PR #15](https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/pull/15), [HF dataset commit 5ce63ca](https://huggingface.co/datasets/BurnyCoder/gphyt-xl-neuron-atlas/commit/5ce63ca5f96efcaa23a864737fb51b5bd67ceaca).
6. Future work: properly trained SAEs (≥ 1e7 tokens) and H4(ii); a stronger steering null (selected PCA/SAE directions from the same screen, and the screen-pool null of addendum §2.5, which was not run); a shear-flow re-check on The Well v2.0; effect-matched nulls for the impulse and pair-additivity controls; a native-vs-rotated comparison with both bases ranked by |·| (the preregistered ranking); clean re-runs of Runs 1A, 2, 3 and 4.
