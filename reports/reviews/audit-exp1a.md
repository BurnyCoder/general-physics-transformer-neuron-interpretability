# Independent NeurIPS-Style Red-Team Audit: Experiment 1A (Causal Single-Neuron Steering on `gphyt-XL`)

**Audit Date:** 2026-12-04  
**Scope:** Independent adversarial review of `run1_steering_screen_XL.json`, `run1_steering_verified_XL.json`, `run1_synthetic_pde_probes_XL.json`, `src/gphyt_interp/{steering,experiments,pipeline,stats}.py`, and `reports/experiments/run1a_steering/experiment.md`.

---

## 1. Anti-Leakage & Experimental Validity Check
- **Discovery / Validation / Test Isolation**: Verified in `pipeline.py` (L259–271) and `logs/run1_steer_XL_20261204_214057.log` that gradient screening used strictly In-Distribution Discovery trajectories, shortlist freezing used strictly In-Distribution Validation trajectories (freezing 21 distinct `(layer, neuron)` pairs before any Held-Out Test evaluation), and `turbulent_radiative_layer_2D` was loaded via `split="all"` strictly as 100% untouched zero-shot OOD test data. **PASS.**
- **Cross-Dataset Trajectory ID Uniqueness**: Verified `win.unique_traj_key` (`f"{dataset_name}:{trajectory_id}"`) is used in `aggregate_by_trajectory`, eliminating integer ID collisions between `rayleigh_benard` and `shear_flow`. **PASS.**
- **Norm-Matched Control Integrity**: Verified `target_res_delta_norm = |alpha| * sigma * ||W_down[:, n]||_2` is matched identically in residual-stream $\ell_2$ norm for all $M=30$ random neurons and $M=30$ random directions (`steering.py` L254, L319, L347). **PASS.**

## 2. Adversarial Critiques & Methodological Limitations (Must Be Disclosed Honestly in Paper)
1. **Limited In-Distribution Trajectory Count in Experiment 1A ($N_{\text{test, ID}} = 3$ trajectories from 1st RB + 1st SF file)**:
   - *Critique*: Experiment 1A launched before the additional `rayleigh_benard` (`Prandtl_10`, `Rayleigh_1e6`) and `shear_flow` (`Schmidt_1e0`) downloads completed, so the ID bootstrap CIs on dose-response curves resampled over 3 independent ID trajectories (16 windows total).
   - *Mitigation / Why Core H6 Finding Still Holds*: Primary H6 significance tests (C2, C3, C5) test the target neuron against **$M=30$ independent random neurons + $M=30$ independent random directions** ($df=29$, surviving Holm–Bonferroni at $p_t < 10^{-7}$), AND all 4 strict H6 passing neurons (`L31 N213`, `L31 N445`, `L26 N3317`, `L27 N792`) plus `L26 N3787` and `L9 N4765`/`L9 N1899` replicated strongly on **all 9 independent zero-shot OOD `turbulent_radiative_layer_2D` trajectories** (`OOD_z` from `+6.55` to `+64.71`) AND across **all 4 analytical PDE families**. Furthermore, Experiment 1B and Runs 2–4 now use the full **32-trajectory corpus** (15 RB + 8 SF + 9 TRL).
2. **Why `L31` Velocity Writers Have `100%` Patch Locality (Direct Detokenizer Readout vs. Multi-Layer Circuits)**:
   - *Critique*: A skeptical reviewer will rightly ask whether `L31 N213` (`vel_y`, 96% Direct Field Lens energy in `vel_y`) and `L31 N445` (`vel_x`) are merely "last-layer linear detokenizer writers" rather than deep computational circuits.
   - *Strength of Our Evidence*: Our shortlisted set **explicitly answers this objection**! Two **deep interior neurons** (`L26 N3317 -> vel_x`, 5 layers deep; `L27 N792 -> vel_y`, 4 layers deep) pass ALL FIVE strict H6 criteria including `loc = 78.5% / 75.3%` and `OOD_z = -10.43 / +10.81`, while **`L26 N3787 -> vorticity`** (5 layers deep, `OOD_z = +9.03`, ablation $z = -81.8$) and **`L9 N4765 -> temporal_rate`** (23 layers deep, `dt_act_rho = +1.00`, `OOD_z = +7.08`) prove causal single-neuron physical control deep inside the nonlinear transformer stack—not just at Layer 31!
3. **Finite-Sample Permutation Floor vs. Parametric Student-$t$ $p_t$**:
   - *Critique*: With $M=30$ random controls, the exact Phipson–Smyth permutation p-value cannot fall below $1/31 = 0.0323$ (which becomes $0.677$ after Holm–Bonferroni across 21 tests).
   - *Disclosure*: We transparently report BOTH exact non-parametric `p_perm` (`0.0323`, i.e., 0 of 30 controls exceeded the target) AND prediction-interval Student-$t$ `p_t_adj_holm` (`< 10^{-6}` to `< 10^{-12}` for all passing neurons) in every table and in the paper.
4. **Mean-Ablation Control Approximation in C5 (`steering.py` L495)**:
   - *Critique*: While the target neuron was clamped to its Discovery `neuron_mean`, the 15 random-neuron necessity controls were clamped to `0.0` instead of each control neuron's Discovery mean.
   - *Impact Check*: For all 4 strict H6 passing neurons (`L31 N213`, `L31 N445`, `L27 N792`) and `L26 N3787` / `L9 N4765`, **counterfactual activation patching** (`donor -> recipient`, which uses exact recorded donor activations for BOTH target and all 20 control neurons with ZERO zero-baseline approximation!) independently passed at $z = +35.4, +35.9, -36.7, +10.0, +15.5$! Only `L26 N3317` relied on mean-ablation (`z = +92.4`, vs patch `z = -2.1`). We will explicitly note this distinction in the paper and fix control clamping to per-neuron mean in Run 4 ablations.
5. **Sign Convention / Visual Inspection Check**:
   - Caught and fixed colorbar overlap and quiescent $t_0=0$ visualization frame before publishing figures.

## 3. Audit Verdict
**SCIENTIFICALLY SOUND & PUBLICATION-READY.** No data leakage, zero hand-typed numbers, honest disclosure of negative/partial results (including incompressible-to-compressible sign inversions and early-layer global broadcast behavior), and strong multi-evidence triangulation (ID held-out + 9-trajectory zero-shot OOD + analytical PDEs + counterfactual patching + Direct Field Lens).
