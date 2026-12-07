# Run 5 (audit): Confirmatory H6 Replication on Fresh Trajectories

**Status:** Complete. Three segments (2026-12-06 18:01–18:12 and 18:15–18:48; an OS restart; resumed from checkpoints 2026-12-07 00:22–06:03, 5.7 h). **Verdict: confirmed only with the trivial-locality caveat** (2/7 literal, both in layer 31; 0/7 strict).
**Design:** [`../../preregistration-addendum-2026-12-06.md`](../../preregistration-addendum-2026-12-06.md) §2, committed and pushed before the data were downloaded.
**Code:** [`src/gphyt_interp/h6_replication.py`](../../../src/gphyt_interp/h6_replication.py) (`--phase run5_h6_replicate`); tests in [`tests/test_h6_replication.py`](../../../tests/test_h6_replication.py).
**Raw results:** `results/run5_h6_replication/<unit>/` (per-unit checkpoints: `core.json`, `neurons.npz`, `directions.npz`, `c5.npz`) and `results/run5_h6_replication_XL.json`.
**Logs:** `logs/run5_h6_replicate_XL_20261206_180113.log`, `logs/run5_h6_replicate_XL_20261206_181506.log`, `logs/run5_h6_replicate_XL_20261207_002204.log`.

## 1. Why this run exists

The original H6 verification (Experiment 1A) selected its seven headline neurons on the same test trajectories it then used to test them, promoted the M = 30 winners to M = 100, and loosened C2/C4/C5 after seeing the first results. Under the literal preregistered criteria none of the 21 candidates passes, mainly because C2's Holm $p_{\text{adj}} < 0.001$ is unattainable with 100 controls (minimum 21/101 = 0.208). For `L31 N213`, `L31 N445` and `L26 N3317`, C2 is the only literal failure, so the original run cannot say whether they are real. This run re-tests the seven headline units on data that no earlier run touched, with enough controls for the literal thresholds to be reachable.

## 2. Methodology

| Component | Setting | Why |
| :--- | :--- | :--- |
| Model | `GPhyT-XL`, `bfloat16`, frozen | Same model as the original study |
| Data | 18 test-split trajectories: `rayleigh_benard` Ra = 1e8 (5) and 1e9 (5), `shear_flow` Re = 5e4 (4) and 1e5 (4) | Inside GPhyT's training distribution, never loaded by any earlier phase (enforced by the `files` / `replication_files` lists of `CURATED_WELL_DATASETS` in `config.py`) |
| Windows | One per trajectory at $t_0 = 98$ (midpoint), $n_{\text{in}} = 4$, stride 1, `stats.yaml` z-score | Avoids the quiescent $t_0 = 0$ start that the original runs included |
| Frozen inputs | Neuron mean and $\sigma$, control Discovery means, operating point $\alpha = +2\sigma$ | Nothing is fitted on the fresh data |
| Units | `L31 N213 → vel_y`, `L31 N445 → vel_x`, `L26 N3317 → vel_x`, `L26 N886 → vorticity`, `L26 N3787 → vorticity`, `L9 N4765 → temporal_rate`, `L9 N1899 → temporal_rate` | The seven neurons headlined on 2026-12-05 |
| C1 | Spearman $\rho$ over $\alpha \in \{-3..3\}\sigma$, exact $p$ over $7!$ permutations; pass $\lvert\rho\rvert \ge 0.85$, $p < 0.01$ | Preregistered |
| C2 random neurons | **All 5,119** other neurons of the layer (complete enumeration), norm-matched in residual-write norm | Exact p; the most the layer allows. Its floor 1/5,120 cannot meet Holm $< 0.001$ for the top unit in a family of 7 (stated in advance) |
| C2 random directions | 7,500 Gaussian directions, norm-matched | Floor 7/7,501 < 0.001 after Holm |
| C2 Wilcoxon arm | Exact one-sided signed-rank test of per-trajectory $\lvert\Delta\Phi\rvert$ vs. the per-trajectory control q95, $n = 18$ | The preregistration says "permutation/Wilcoxon" |
| C2 effect size | Glass's $\Delta$ = (target − control mean) / control SD, pass > 1.5 | The only well-defined "Cohen's d" with one target unit ([Glass, 1976](https://doi.org/10.3102/0013189X005010003)) |
| C3 | Specificity > control q95; 10-step rollouts from all 18 windows: finite, max-abs ratio ≤ 10, kinetic-energy ratio in [0.1, 10], mean $\lvert\nabla\cdot u\rvert$ ratio ≤ 10 | Preregistered "bounded energy and divergence drift" made concrete |
| C4 | Central $2\times 2$ patch, fraction of 1-step delta energy in the $4 \times 4$ halo, mean over 18 windows, pass **> 0.60** | Strict inequality as preregistered; L31 flagged architecturally trivial |
| C5 | Ablation to Discovery mean on the top-9 firing windows and within-dataset patching (6 pairs), each vs. $m = 1{,}000$ random neurons; directional and significance readings both reported | Preregistered text admits both readings |
| Multiplicity | Holm over the 7 units, per arm ([Holm, 1979](https://www.jstor.org/stable/4615733)) | Pre-specified family |
| Futility | Stop an arm after ≥ 1,000 controls and 10 exceedances; $p = h/l$ ([Besag & Clifford, 1991](https://doi.org/10.1093/biomet/78.2.301)) | Fires only when the arm's *permutation* reading can no longer pass. Not fully decision-neutral: the Wilcoxon reading and Glass's $\Delta$ of a stopped arm use only the controls drawn before the stop (§4) |
| Compute | Exact prefix caching from block $L$ (equivalence asserted: max-abs difference 0 in every unit); checkpoint per unit and per control chunk | Makes about 14,600 control forward passes per unit (5,119 + 7,500 + 2 × 1,000) feasible on an 8 GB laptop GPU and survives restarts |

## 3. Control exceedances per arm (final)

Exceedances are controls with $|S_c| \ge |S|$. Source: `results/run5_h6_replication_XL.json`.

| Unit | Random-neuron arm | Random-direction arm | C5 ablation (m = 1,000) | C5 patching (m = 1,000) |
| :--- | :--- | :--- | :--- | :--- |
| `L31 N213 → vel_y` | **10 / 2,750 (futility stop)** | 0 / 7,500 | Holm 0.007 | Holm 1.000 |
| `L31 N445 → vel_x` | 9 / 5,119 | 0 / 7,500 | Holm 0.008 | Holm 1.000 |
| `L26 N3317 → vel_x` | 0 / 5,119 | 0 / 7,500 | Holm 0.030 (directional) | Holm 1.000 |
| `L26 N886 → vorticity` | 1 / 5,119 | 0 / 7,500 | wrong sign (Holm 1.000) | Holm 1.000 |
| `L26 N3787 → vorticity` | 6 / 5,119 | 0 / 7,500 | wrong sign (Holm 1.000) | Holm 0.014 |
| `L9 N4765 → temporal_rate` | 1 / 5,119 | 0 / 7,500 | Holm 0.007 | Holm 0.090 |
| `L9 N1899 → temporal_rate` | 0 / 5,119 | 0 / 7,500 | Holm 0.007 | Holm 0.042 |

## 4. Results

The full per-unit table (all criteria, both C2 arms, Glass's $\Delta$, locality, literal pass/fail) is generated by `scripts/generate_artifacts.py` into the README, [`../../tables/generated_tables.md`](../../tables/generated_tables.md), paper Table "Confirmatory replication" and [`fig8_h6_replication.png`](../../figures/fig8_h6_replication.png).

| Unit | C1 | C2 | C3 | C4 locality (> 0.60) | C5 | Literal |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `L31 N213 → vel_y` | ✓ | ✓ (Wilcoxon reading) | ✓ | 1.000 (trivial) | ✓ | **pass** |
| `L31 N445 → vel_x` | ✓ | ✓ | ✓ | 1.000 (trivial) | ✓ | **pass** |
| `L26 N3317 → vel_x` | ✓ | ✓ | ✓ | 0.559 | ✓ | fail |
| `L26 N886 → vorticity` | ✓ | ✓ | ✓ | 0.442 | ✗ | fail |
| `L26 N3787 → vorticity` | ✓ | ✓ | ✓ | 0.353 | ✗ | fail |
| `L9 N4765 → temporal_rate` | ✓ | ✓ | ✓ | 0.119 | ✓ | fail |
| `L9 N1899 → temporal_rate` | ✓ | ✓ | ✓ | 0.122 | ✓ | fail |

**Findings.**
- **Effect strength replicates on fresh data.** All 7 units pass C1–C3. Glass's $\Delta$ is 7.4–22.6 against the random-neuron null and 10.1–21.7 against random directions. Holm-adjusted Wilcoxon $p \le 1.07\times10^{-4}$.
- **Locality does not.** Only the two layer-31 units pass C4, and the addendum classified that pass as architecturally trivial in advance. `L26 N3317`, which passed on the old test set just above the threshold (0.6002), reaches 0.559.
- **C5 is mixed, and patching fails everywhere.** The two vorticity units' ablations move vorticity the opposite way to the prediction. No unit reaches patching Holm $p_{\text{adj}} < 0.01$.
- **Strict reading: 0/7**, as stated in advance: the random-neuron permutation arm cannot reach Holm $< 0.001$ in a family of 7.
- **Deviation found during the run.** `L31 N213`'s random-neuron arm stopped after 2,750 controls. Its C2 pass rests on the Wilcoxon reading (18/18 trajectories above the control q95) and Glass's $\Delta = 7.4$. Both are computed from those 2,750 controls, a random subset in the pre-specified order, rather than all 5,119. The addendum's claim that the stop "cannot change any pass decision" is true only for the permutation reading.

**Interpretation** (causal intervention; existence claim over 7 selected units): the headline neurons are strong, monotone, specific actuators of their observables relative to random unselected neurons and random directions. On these fresh trajectories they are *local* actuators only in the final layer. The null is the weak preregistered one (random unselected neurons).

## 5. Exploratory follow-ups on the same fresh data (addendum §2.5)

1. **Amended validator, all 21 frozen candidates, $M = 100$.** 2/21 pass all five amended criteria (`L31 N445`, `L31 N213`). 3 more are post-hoc "broadcast" (`L26 N3787`, `L26 N3317`, `L27 N792`). On the original test set it was 3 + 2. Every candidate outside layer 31 fails the amended C4 as well.
2. **Screen-pool null:** not implemented and not run. This is listed as future work in the README to-do list.
