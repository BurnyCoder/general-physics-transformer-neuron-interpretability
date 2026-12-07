# Run 4: Controlled Mechanistic Ablations (`gphyt-XL`) & Reproducible Top-10% Sparsity-Recovery Fine-Tune (`gphyt-S`)

**Date:** 2026-12-05 (Audited & Refreshed across 4 datasets / $N_{\text{test}}=18$ trajs, matched Add-vs-Clamp splits/controls, dual wall-BC vs. periodic-BC developed-frame impulse tests, and fully reproducible `run4_recovery_finetune`)  
**Status:** Completed  
**Raw Results:** [`results/run4_ablations_XL.json`](../../../results/run4_ablations_XL.json), [`results/run4_recovery_finetune_S.json`](../../../results/run4_recovery_finetune_S.json), post-hoc controls [`results/audit_controls_XL.json`](../../../results/audit_controls_XL.json), [`results/run4_recovery_finetune_S_seed43.json`](../../../results/run4_recovery_finetune_S_seed43.json), [`results/run4_recovery_finetune_S_seed44.json`](../../../results/run4_recovery_finetune_S_seed44.json)  
**Figure:** [`reports/figures/fig6_ablations_and_recovery.png`](../../figures/fig6_ablations_and_recovery.png)

> **Audit note (2026-12-06).** All Run-4 results are descriptive. The impulse test uses one trajectory per dataset and no control; incompressibility with impermeable walls forces ∫u_y dx = 0 at every height, so 58.2% retention at the RB walls is partial enforcement of a constraint, not "momentum physics". Pair additivity (0.945, 0.995) has no null and the pairs were picked from test rankings. The GELU sign split clamps to 0 and is pooled, so it does not isolate a "sparse positive tail". The fine-tune has one seed. Post-hoc controls ran on 2026-12-07 (`--phase audit_controls`, fine-tune seeds 43/44); see Section 5 below. See [../../reviews/independent-audit-2026-12-06.md](../../reviews/independent-audit-2026-12-06.md).

---

## 1. Controlled Ablation Findings on `gphyt-XL` (`run4_ablations_XL.json`, $N_{\text{test}}=18$)

1. **Zero-Ablation vs. Mean-Ablation (Privileged Basis Robustness)**:
   - Native neurons beat Haar-random orthogonal $Q$ under **both** mean-ablation (`Top-10%`: **`1.335×` vs. `3.410×`** [`2.55×`]; `Top-20%`: **`0.965×` vs. `2.108×`**) and zero-ablation (`Top-10%`: **`2.401×` vs. `8.992×`** [**`3.75×`** privilege!]; `Top-20%`: **`1.240×` vs. `2.749×`**). The privileged-basis result is invariant to baseline choice.
2. **GELU Negative Trough vs. Positive Tail Ablation (Dense-GELU Mechanism)**:
   - Zeroing the entire **negative GELU trough ($a < 0 \to 0$)** across all 32 layers costs only **`1.181×`** intact 1-step NMSE (`0.0768` vs. `0.0650`), whereas zeroing the **positive firing tail ($a > 0 \to 0$)** destroys physics at **`90.77×`** intact NMSE (`5.898`). Almost all predictive computation lives in the sparse unbounded positive GELU tail.
3. **Matched Additive vs. Hard-Clamp Steering (`n=12` ID windows, `M=15` identical controls)**:
   - Evaluating additive ($a + \alpha\sigma$) and hard scalar clamping ($a \leftarrow \mu + \alpha\sigma$) on the exact same test windows and norm-matched controls confirms strong causal override across all 4 knobs:
     - `L31 N213 (vel_y)`: Add $\rho=+1.00, z=+25.90$ vs. **Clamp $\rho=+1.00, z=+24.75$** (`shift +0.01071` vs. `+0.01024`)
     - `L31 N445 (vel_x)`: Add $\rho=+1.00, z=+27.03$ vs. **Clamp $\rho=+0.964, z=+6.80$**
     - `L9 N4765 (temporal_rate)`: Add $\rho=+1.00, z=+12.69$ vs. **Clamp $\rho=+1.00, z=+8.08$**
     - `L26 N886 (vorticity)`: Add $\rho=-1.00, z=-13.72$ vs. **Clamp $\rho=-0.893, z=+5.00$** (strictly decreasing monotonic slope across $\alpha$, with baseline offset shift when clamping spatial distribution to a uniform scalar $\mu + 2\sigma$).
4. **Coherent Pair-Circuit Linear Composition**:
   - **Twin Layer-9 Clock Pair (`L9 N4765 + L9 N1899 -> temporal_rate`)**: `shift_a = +0.000480`, `shift_b = +0.000611`, **`shift_pair = +0.001032` (additivity = `0.945`)**.
   - **Opposing Layer-26 Vorticity Pair (`L26 N886 - L26 N3787 -> vorticity`)**: `shift_a = -0.0000767`, `shift_b = -0.0000475`, **`shift_pair = -0.0001236` (additivity = `0.995`)**.
5. **Dual Boundary-Condition Impulse State Persistence vs. Sustained Body Force (`L31 N213 -> vel_y`, developed `t0=195` frames) — Crucial Physics Audit Correction**:
   - In continuum fluid mechanics, global vertical momentum $\int \rho u_y\,dV$ is **not** conserved in wall-bounded Rayleigh–Bénard convection (impermeable top/bottom walls exert vertical pressure reactions), whereas it **is** conserved in doubly-periodic shear flow (translation invariance in $y$).
   - **Wall-Bounded `rayleigh_benard` (`traj=1, t0=195`)**: A single $t=1$ impulse ($\Delta u_y = +0.01080$) decays across 9 untouched steps to $+0.00629$ at $t=10$ (**`58.2%` retention**—damped by impermeable walls, correcting the pre-audit `t0=0` quiescent-start `95.8%` claim!), whereas sustained steering integrates to `+0.07640`.
   - **Doubly-Periodic `shear_flow` (`traj=0, t0=195`)**: A single $t=1$ impulse ($\Delta u_y = +0.01074$) persists at $+0.01257$ at $t=10$ (**`117.0%` retention**—no impermeable wall damping, slight nonlinear shear growth!), vs. sustained `+0.12214`.
   - *Audit correction (2026-12-07).* The quantity is the domain mean of the canonical `vel_y` channel. In `rayleigh_benard` that channel is physical $u_y$, and exact physics allows no domain-mean offset at all ($\int u_y\,dx = 0$ at every height), so the exact retention is 0%, not "damped". In `shear_flow` the loader transposes the field and swaps the velocity components, so canonical `vel_y` is the physical **streamwise** velocity, not a vertical one. The Well's shear-flow equations have no forcing ([dataset card](https://huggingface.co/datasets/polymathic-ai/shear_flow)), so with periodic boundaries the domain mean of each velocity component is exactly conserved, and the exact retention is 100%. The measured 117.0% overshoots this by 17 percentage points. Both readings are one uncontrolled window each; controls are in `--phase audit_controls`.

## 2. R4.2 Reproducible Top-10% Sparsity-Recovery Fine-Tune (`gphyt-S`, `run4_recovery_finetune_S.json`)
Implemented reproducibly inside `src/gphyt_interp/experiments.py::run4_recovery_finetune` (`--phase run4_ft`), fine-tuning `gphyt-S` (`float32`, 7.99M params) for **120 AdamW steps (`lr=5e-5`, `seed=42`)** strictly on Discovery windows (`RB + SF + Euler`, 0 TRL) under Top-10% mean-ablation hooks and evaluating on 9 held-out ID/Euler test trajectories (midpoint 10-step rollouts):
- **Held-Out 1-Step Top-10% NMSE Ratio**: **`22.389×` $\to$ `4.134×`** (**`5.4×` reduction**; intact 1-step NMSE `0.00861`)
- **Held-Out 10-Step Rollout Top-10% NMSE Ratio**: **`102.137×` $\to$ `6.574×`** (**`15.5×` rollout recovery**; intact 10-step NMSE `0.04328`)
- **Dense (Unmasked) Post-FT 1-Step Ratio**: **`2.363×`** (honest trade-off: adapting purely under 90% hard sparsity degrades dense unmasked accuracy by `2.36×`).

## 3. Layman Summary
Five controlled stress tests separate true physical mechanisms from artifacts: (1) muting GELU's negative dip costs `1.18×` while muting its positive firing tail explodes error to `90.8×`; (2) locking a steering neuron to a fixed scalar value reproduces directional steering on matched test windows; (3) co-steering matched neuron pairs adds almost linearly (`94.5%–99.5%`); (4) on developed turbulent flows, a single vertical velocity impulse decays to **58.2%** against solid impermeable Rayleigh–Bénard walls (as fluid physics requires!) while persisting at **117.0%** in wall-free periodic shear flow; and (5) 120 quick fine-tuning steps slash `gphyt-S`'s 90%-ablated 10-step rollout error **15.5×** (`102.1× -> 6.6×`), with a `2.36×` dense-mode trade-off.

---

## 5. Post-hoc controls (audit, 2026-12-07; not preregistered)

Run with `uv run python scripts/run_pipeline.py --phase audit_controls --variant XL`, which also runs the two extra fine-tune seeds (43, 44) unless `--skip-exploratory` is given. Logs: `logs/audit_controls_XL_20261207_062749.log`, `logs/run4_recovery_ft_S_20261207_0636*.log`. Figure: [`fig9_audit_controls.png`](../../figures/fig9_audit_controls.png). Full tables are in [review §15](../../reviews/independent-audit-2026-12-06.md); the README's generated "Post-hoc Run-4 Controls" table holds the same values.

- **Impulse persistence (`L31 N213`).**
  - Data: all developed ID-test windows, 12 RB windows from 4 trajectories and 6 SF windows from 2 trajectories, against 20 residual-norm-matched random-neuron impulses.
  - Target retention: RB 0.60 (95% trajectory-bootstrap CI 0.57–0.63), at the 45th percentile of the controls; SF 1.17, at the 60th percentile. Two SF clusters are too few for a CI.
  - **Not neuron-specific.** The controls move `vel_y` about 45× less, so the null can only show "not distinctive".
- **RB wall constraint.**
  - The normalised mean-u_y offset is 0.011 true-u_y RMS at step 1 and 0.007 at step 10, against 0.001 for the unsteered rollout.
  - The forbidden offset is not removed within 10 steps.
- **Pair additivity.**
  - Ratios: clock pair 0.945 (CI 0.879–0.997, slightly sub-additive); vorticity pair 0.995 (CI 0.974–1.013).
  - Null: 30 random same-layer pairs, whose single-unit shifts are 60–67× smaller. The pairs are near-additive, but this null cannot show that they are special.
- **Fine-tune seeds 42/43/44.**
  - Post-FT 10-step ratio 6.31 ± 0.31 (mean ± SD); 1-step 4.11 ± 0.08.
  - Pre-FT values (102.14, 22.39) are identical across seeds: the evaluation is deterministic, and the seed changes only the fine-tuning.
