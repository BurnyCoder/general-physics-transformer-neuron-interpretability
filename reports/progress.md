# Research Progress Log — Independent Scientific Audit & Remediation

**Last Updated:** 2026-12-05 15:01 CET  
**Status:** **100% COMPLETE** (All 8 audit & remediation steps finished, verified, merged to `main`, and archived to Hugging Face).

---

## Completed Remediation Summary

1. **4th Preregistered Dataset & Strict Zero-Leakage Isolation (`b6cbae7`)**: Downloaded `euler_multi_quadrants_openBC` (`chunk_40`, 5.05 GB, 10 trajs) with physical velocity recovery $\mathbf{u} = \mathbf{m}/\rho$ (`3.4×` lower NMSE than raw momentum); enforced 100% zero-shot isolation of `turbulent_radiative_layer_2D` (`0` TRL trajectories in Discovery/Validation across every phase).
2. **Core Scientific & Statistical Fixes (`b6cbae7`, `0e8ba65`)**: Remediated all 21 defects across `src/gphyt_interp/`, `scripts/generate_artifacts.py`, `site/`, `docs/`, `reports/literature-review.md`, `reports/state-of-the-art-review.md`, and `paper.tex` bibliography (8 corrupted citations fixed + 6 methodological references added); expanded automated tests to **17/17 passing (`pytest -q`)** and **0 lint errors (`ruff`)**.
3. **Full GPU Verification Suite Re-Execution (`2316538`, `4474ecb`, final commits)**:
   - **Run 0**: 4-domain intact baseline across 42 Well trajectories (`0.051× / 0.203× / 0.107× / 0.876×` persistence).
   - **Run 1A-v2**: 21 frozen Validation candidates evaluated on all 6 ID + 9 OOD test trajectories ($M=100$ controls on top 8 knobs, Shapiro–Wilk normality, pixelwise RMS specificity, active-channel C4 + step-3 persistence + trivial `L31` flag, signed `m=25` Discovery-mean C5 ablation, analytical PDEs) -> **H6 Confirmed** (`3` strict local incl. 5-layer-deep `L26 N3317` + `2` deep vorticity passes + twin Layer-9 clock dials).
   - **Run 1B-v2 & Run 2-v2 ($N_{\text{test}}=18$)**: Shattered $n=9$ Holm power floor ($p_{\text{adj}} = 2.67\times 10^{-5}$); real midpoint 10-step PCA (`1.225×` vs. native `1.606×` vs. Orth-$Q$ `22.92×`); `n_null=1000` Lie-exp $SO(128)$ rotation (`H2b` falsified); 163k-neuron Pearson/Spearman/purity census (`H3a` falsified on selectivity/purity); unbiased `rand20` MWU subcircuits & recovery (`H3b` & `H5` falsified, median recovery `0.000`, `all40` selection bias exposed); 4-scale `S->XL` Top-10% `3.439× -> 1.335×` ($\rho=+1.00$).
   - **Run 3-v2 (12 JumpReLU BatchTopK SAEs @ `32,768` tokens / `1,200` steps + 12-obs Lasso Probes)**: Per-feature `val_fvu = 0.1144 / 0.0868 / 0.0765`, `dead = 93.3–95.9%`, `0.0%` near-copies; **SAEs beat sparsity-matched native neurons (`L0=32`) by `+39% / +94% / +46%`** on held-out selectivity; **Native GELU neurons beat SAE atoms `10/15` on matched gradient-screened causal steering (`4/5` in `L27`, `3.86 vs 1.50`)**.
   - **Run 4-v2**: Zero vs. mean ablation, GELU positive tail (`1.181×` vs. `90.77×`), matched Add-vs-Clamp, pair additivity (`0.945` / `0.995`), dual-BC developed-frame impulse (`RB` wall-BC `58.2%` vs. `SF` periodic-BC `117.0%`), and reproducible `GPhyT-S` R4.2 FT (`102.14× -> 6.57×`, `15.5×` gain; dense `2.36×`).
4. **Publication Artifacts, Paper PDF, Independent Audit, PR Merge, & HF Sync**: Regenerated all 45 deterministic outputs (`scripts/generate_artifacts.py`, `--check` exit 0), compiled 22-page `reports/paper.pdf` (`0` errors, `0` warnings, `398` macros, `37/37` citations), wrote `reports/reviews/independent-scientific-audit-2026-12-05.md`, merged PR to `main`, and synchronized results & v2 SAE checkpoints to Hugging Face.
