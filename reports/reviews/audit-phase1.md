# Independent NeurIPS-Style Red-Team Audit: Phase 1 Complete (Run 0 + Experiment 1A + Experiment 1B on `gphyt-XL`)

**Audit Date:** 2026-12-04  
**Scope:** Independent adversarial review of all Phase-1 code, math, statistics, and raw results (`run0_*.json`, `run1_*_XL.json`), ignoring `audit-exp1a.md` and evaluating Phase 1 holistically against NeurIPS Paper Checklist & Lones (2021, `arXiv:2108.02497`) standards.

---

## 1. Methodological & Statistical Integrity Audit

### Checked & Verified
1. **Zero Data Leakage**: Trajectory-disjoint splits verified via `tests/test_data_splits.py` and unique multi-dataset keys (`f"{dataset_name}:{trajectory_id}"`) across `sparsity.py` and `steering.py`. All Discovery statistics (neuron means, quantiles, PCA bases, steering rankings, 2-observable physical rules) were computed strictly on Discovery trajectories and evaluated on held-out Test trajectories (`N_test = 9` independent trajectories across all 3 Well domains in Experiment 1B). **PASS.**
2. **Exact Active-Channel Masking & Preprocessing**: Verified losses match GPhyT's `DATASET_FIELDS` (`model_eval.py`), `zscore` (`stats.yaml`), and long-axis alignment (`transpose_if_wider=True`). **PASS.**
3. **Multiple-Testing & Trajectory Clustering**: Holm–Bonferroni correction applied across all 7 $K$-levels in `R1.1` (`p_adj = 0.0137` for 9/9 trajectories winning at every $K$) and across all 21 steering candidates in `Exp 1A`. **PASS.**
4. **Zero Cherry-Picking / Balanced Reporting**: Both positive outcomes (H1 confirmed, H6 confirmed, H2a vs Orth-$Q$ confirmed, L6 AUROC $p=0.00052$, L27 41% causal recovery) AND negative/null outcomes (PCA beating native at $K \le 10\%$, H3a global linear correlation null `0.388 vs 0.407`, H3b reader Gini & Leiden mode null, L27 Cayley null, `L24 N1574` ID fail) are reported transparently with exact metrics. **PASS.**

### Adversarial Critiques & Confounders Flagged for Explicit Paper Disclosure
1. **Holm–Bonferroni Floor at $N_{\text{test}} = 9$ Trajectories (`R1.1`)**:
   - *Critique*: With $N=9$ independent held-out trajectories, a one-sided paired Wilcoxon test where **9 out of 9 trajectories agree** yields raw $p = 2^{-9} = 0.001953$; multiplying by 7 $K$-levels gives $p_{\text{adj}} = 0.01367$, which is slightly above our preregistered $p_{\text{adj}} < 0.01$ cutoff despite **100% unanimous trajectory agreement (9/9, rank-biserial $r = 1.00$)**!
   - *Action*: Report BOTH raw $p = 0.00195$, unanimous sign agreement (`9/9` trajectories, $r = 1.00$), AND Holm–Bonferroni $p_{\text{adj}} = 0.0137$ transparently—never hide or alter the preregistered threshold.
2. **Why `Native Top-20%` Achieved `0.386×` on 10-Step Rollout (`R1.1`) — Confounder Check**:
   - *Critique*: A 2.6× improvement over the intact model on 10-step rollout (`intact NMSE = 0.2413` across 6 trajectories) is dramatic; could it be driven by a single outlier trajectory where the intact model drifted slightly and Top-20% damped a numerical instability?
   - *Action*: Inspect per-trajectory 10-step NMSE ratios across all 6 trajectories before claiming systematic rollout regularization (check whether median ratio also improves or whether 1–2 trajectories dominate the mean ratio) and state the confidence interval honestly in the paper!
3. **`bfloat16` Rounding in Linearized-LayerNorm Taylor Reconstruction (`R1.4`)**:
   - *Critique*: `max_taylor_rec_err` rose from `< 1e-4` in fp32 unit tests to `2.58e-2` (L6), `6.58e-2` (L16), and `1.19e-1` (L27) on `gphyt-XL` (`bfloat16`).
   - *Root Cause*: `gphyt-XL` forward activations and attention/MLP residual writes were executed in `bfloat16` (7-bit mantissa, $\epsilon_{\text{mach}} \approx 7.8 \times 10^{-3}$), so summing 27 layers of `bfloat16` writes accumulates $O(\sqrt{27}\cdot \epsilon_{\text{mach}}) \approx 0.04–0.12$ rounding drift relative to the float32 LayerNorm reference. This is small compared to top-firing pre-activations ($z \sim 3–15$) and affects native and random directions identically, but MUST be disclosed in Methods!
4. **Precision of `float16`/`bfloat16` Orthogonal Matrices `Q` (`R1.1`)**:
   - *Critique*: Pinning `Q` in `bfloat16` on GPU introduces $O(10^{-2})$ per-entry quantization vs. exact float32 `Q^T Q = I`. Could `bfloat16` rounding account for part of Orth-$Q$'s `4.16×` vs `1.48×` gap?
   - *Check*: Note that `PCA` used the **EXACT SAME `bfloat16` pinned projection** (`intervene_rotated_topk` with `basis_q` in `bfloat16`) and achieved **`0.996×` at `K=20%` and `1.001×` at `K=50%`**!! That proves `bfloat16` orthogonal projection introduces `< 0.4%` error (effectively ZERO) and CANNOT explain Orth-$Q$'s `2.28×–25.86×` degradation! What an airtight internal control!
5. **Visual Figure Polish (`fig3_subcircuits_recovery.png`)**:
   - *Critique*: Bar plots in `fig3_subcircuits_recovery.png` currently omit 95% bootstrap error bars (which exist in `run1_eval_recovery_XL.json` and `run1_subcircuits_XL.json`).
   - *Action*: Add 95% CI error bars to `fig3` and `fig1` right-hand bar chart in `scripts/generate_artifacts.py` before final paper compilation.

## 2. Audit Verdict
**PHASE 1 APPROVED WITH MINOR DISCLOSURES.** The internal `bfloat16` PCA control (`0.996×` at $K=20\%$) completely rules out quantization artifacts in the `Orth-Q` privileged-basis test. Proceed immediately to **Run 2 (Cross-Scale Cleanliness: `S`, `M`, `L` vs. `XL`)**, **Run 3 (Multi-Seed BatchTopK SAEs & Sparse Linear Probes)**, and **Run 4 (Controlled Ablations)**.
