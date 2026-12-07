# Run 5 (audit): Confirmatory H6 Replication on Fresh Trajectories

**Status:** Running (started 2026-12-06 18:01; interrupted by an OS restart; resumed from checkpoints 2026-12-07 00:22). Units 1–4 of 7 complete, unit 5 in progress at the time of writing (2026-12-07 01:26).
**Design:** [`../../preregistration-addendum-2026-12-06.md`](../../preregistration-addendum-2026-12-06.md) §2, committed and pushed before the data were downloaded.
**Code:** [`src/gphyt_interp/h6_replication.py`](../../../src/gphyt_interp/h6_replication.py) (`--phase run5_h6_replicate`); tests in [`tests/test_h6_replication.py`](../../../tests/test_h6_replication.py).
**Raw results:** `results/run5_h6_replication/<unit>/` (per-unit checkpoints: `core.json`, `neurons.npz`, `directions.npz`, `c5.npz`) and, when complete, `results/run5_h6_replication_XL.json`.
**Logs:** `logs/run5_h6_replicate_XL_20261206_180113.log`, `logs/run5_h6_replicate_XL_20261206_181506.log`, `logs/run5_h6_replicate_XL_20261207_002204.log`.

## 1. Why this run exists

The original H6 verification (Experiment 1A) selected its seven headline neurons on the same test trajectories it then used to test them, promoted the M = 30 winners to M = 100, and loosened C2/C4/C5 after seeing the first results. Under the literal preregistered criteria none of the 21 candidates passes, mainly because C2's Holm $p_{\text{adj}} < 0.001$ is unattainable with 100 controls (minimum 21/101 = 0.208). For `L31 N213`, `L31 N445` and `L26 N3317`, C2 is the only literal failure, so the original run cannot say whether they are real. This run re-tests the seven headline units on data that no earlier run touched, with enough controls for the literal thresholds to be reachable.

## 2. Methodology

| Component | Setting | Why |
| :--- | :--- | :--- |
| Model | `GPhyT-XL`, `bfloat16`, frozen | Same model as the original study |
| Data | 18 test-split trajectories: `rayleigh_benard` Ra = 1e8 (5) and 1e9 (5), `shear_flow` Re = 5e4 (4) and 1e5 (4) | Inside GPhyT's training distribution, never loaded by any earlier phase (enforced by `REPLICATION_FILES` / `STUDY_FILES` in `config.py`) |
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
| Futility | Stop an arm after ≥ 1,000 controls and 10 exceedances; $p = h/l$ ([Besag & Clifford, 1991](https://doi.org/10.1093/biomet/78.2.301)) | Fires only when the arm can no longer pass, so it cannot change a pass decision |
| Compute | Exact prefix caching from block $L$ (equivalence asserted: max-abs difference 0 in every unit so far); checkpoint per unit and per control chunk | Makes about 14,600 control forward passes per unit (5,119 + 7,500 + 2 × 1,000) feasible on an 8 GB laptop GPU and survives restarts |

## 3. Interim observations from the logs (not the verdict)

These are raw counts from the run logs, reported so that progress is visible. The verdict comes only from `results/run5_h6_replication_XL.json` once all seven units are done, through the generated table below.

| Unit | Random-neuron arm | Random-direction arm | Source |
| :--- | :--- | :--- | :--- |
| `L31 N213 → vel_y` | Futility stop: 10 exceedances in the first 2,750 of 5,119 neurons | 0 / 7,500 | `run5_h6_replicate_XL_20261206_180113.log` |
| `L31 N445 → vel_x` | 9 / 5,119 | 0 / 7,500 | `run5_h6_replicate_XL_20261206_181506.log` |
| `L26 N3317 → vel_x` | 0 / 5,119 | 0 / 7,500 | `…_181506.log`, `…_20261207_002204.log` |
| `L26 N886 → vorticity` | 1 / 5,119 | 0 / 7,500 | `…_20261207_002204.log` |
| `L26 N3787 → vorticity` | 6 / 5,119 | running | `…_20261207_002204.log` |

Read with care: C2 also has a Wilcoxon route and an effect-size condition, and C1, C3, C4 and C5 are evaluated separately. In particular, a random-neuron futility stop for `L31 N213` does not by itself decide C2.

## 4. Results

The per-unit table (all criteria, both C2 arms, Glass's $\Delta$, locality, literal pass/fail) is generated into [`../../tables/generated_tables.md`](../../tables/generated_tables.md), the README and paper Table "Confirmatory replication" by `scripts/generate_artifacts.py`. It will appear there when the run finishes.

## 5. Exploratory follow-ups on the same fresh data (addendum §2.5)

1. All 21 frozen candidates re-run with the published (amended) validator at $M = 100$, to see whether the amended verdicts replicate.
2. A stronger "screen-pool" null (the target vs. the other top-1% screened neurons for the same observable and layer). Run only if compute allows; skipped otherwise, and said so.
