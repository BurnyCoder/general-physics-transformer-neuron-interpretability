# Experiment 1B Learnings: Engineering Breakthroughs & Independent Audit Discoveries

> **Audit note (2026-12-06/07).** Item 5's "falsifying axis recovery (H2b)" applies a post-hoc "0% of axes > 0.8" rule. The preregistered H2b rule (optimized rotation beats random orthogonal, p < 0.001) **passes** (cos 0.253–0.281 vs. null 0.2402, p = 1/1001), against a weak null (random matrices, not the optimizer on rotated data) and in SO(128), not SO(5120). Item 3's pooled ratios are a ratio of means dominated by TRL (97.5% of the denominator); per trajectory, H1 is falsified in-distribution (all 6 RB/SF trajectories > 2×). Item 4's "0.000 median recovery" was a zero-fill artifact (recovery was set to 0 whenever ablation damage was ≤ 1e-10); restricted to units with positive damage, the median is 0.53–0.61 at L16/L27 and hits the 1.5 clip at L6. H5 is still falsified as written. See [`../../reviews/independent-audit-2026-12-06.md`](../../reviews/independent-audit-2026-12-06.md).

1. **Host RAM & PCIe Bottlenecks Eliminated (`15.2 GB -> 1.8 GB` RAM; `10% -> 100%` GPU)**:
   - Staging PCA first, freeing `sample_matrix` per layer, and pinning one `bfloat16` orthogonal basis seed at a time on `cuda:0` accelerated 32-layer $d_{\text{mlp}}=5120$ orthogonal sweeps >400×. Multiplying the 5 KB linearized-LN vector on the weight GPU device accelerated `R1.4` subcircuits ~1000×.
2. **Audit Correction #1 — Pre-Audit `0.386×` Rollout Denoising Was a `t0=0` Startup Artifact**:
   - Re-running 10-step rollouts on developed trajectory midpoints across all **18 held-out trajectories** (4 datasets, WITH real PCA!) overturned the pre-audit `0.386×` "61% rollout stabilization" headline: Native Top-20% 10-step rollout ratio is **`1.606×`** (vs. Orth-$Q$ `22.92×`, $14.3\times$ privilege, $p_{\text{raw}}=3.81\times 10^{-6}$), while **real PCA achieves `1.225×`** ($p=7.69\times 10^{-3}$; `1.444×` vs. `11.10×` at Top-10%!)—replacing the fabricated pre-audit `0.692×` PCA placeholder.
3. **Audit Correction #2 — Per-Dataset Sparsity Confounder**:
   - Because `intact_nmse` spans 3 orders of magnitude across domains (`SF 0.00004`, `RB 0.002`, `Euler 0.007`, OOD `TRL 0.127`), pooled ratios (`1.348×` at 10%, `0.970×` at 20%) are heavily weighted by `TRL` (`1.06× / 0.89×`), whereas high-precision ID flows (`RB`, `SF`) show much larger relative ratios (`20.0×`, `523×`) even at small absolute NMSE. Crucially, the basis hierarchy **`PCA < Native << Orth-Q << Random-K`** holds unanimously inside **every individual dataset**.
4. **Audit Correction #3 — Selection Bias in Subcircuits & Rule Recovery (`all40` vs. Unbiased `rand20`)**:
   - Comparing mixed `top20 + rand20` native neurons against 40 uniformly random directions manufactured spurious significance (`all40` Gini $p=0.001$–$0.012$; `all40` AUROC $0.806$–$0.839$, $p \le 0.0024$). Restricting to the unbiased `rand20` subset with unpaired Mann–Whitney U tests and corrected post-GELU random-direction Jacobians (`W_up^T (GELU'(z) * q)`) revealed **null Gini (`p=0.093–0.350`)**, **null AUROC (`p=0.268–0.553`)**, and **`0.000` median recovery** in all 3 layers—cleanly falsifying H3b (mostly) and H5.
5. **Audit Correction #4 — Lie-Exp $SO(d)$ Rotation Falsification (`n_null=1000`) & Spearman/Purity Census**:
   - With `n_null=1000` Haar draws and `det(Q_init)=+1`, Lie-exp optimization achieved `cos=0.253–0.281` vs. null `0.2402` ($p=0.0010$), yet **`0.0%` of axes aligned $>0.80$** and rotated kurtosis (`8.5–22.9`) far exceeded native (`2.9–4.0`)—falsifying axis recovery (H2b). In the census, native units lost to random directions on **both** Pearson $|r|$ (`0.397 vs 0.419`), preregistered Spearman $|\rho|$ (`0.426 vs 0.436`), AND $>p_{95}/>p_{99}$ tail purity ($p=0.997, 0.861$).

**Audit, 2026-12-07: clean re-run.**

1. **Deterministic re-runs make provenance checks cheap.**
   - Every stage is seeded, and bf16 inference on the same GPU is deterministic. The re-run therefore reproduced the stored files bit for bit, and a leaf-by-leaf comparison (`run1_consistency.max_shared_numeric_rel_diff`) was enough to close the provenance gap.
   - The comparison is only as wide as the shared keys, so we also compared the census `.npz` by SHA-256.
2. **A per-channel metric needs a policy for quiescent frames.**
   - The preregistered per-channel NMSE divides each channel's error by that channel's power plus 1e-6.
   - On the Rayleigh–Bénard t0 = 0 windows the velocity is almost zero. Those windows then dominate any mean, and the pooled Top-20% ratio becomes 176×.
   - Reporting both all-window and developed-window (t0 > 0) readings keeps the result honest. The verdict is the same under both.
3. **Test the control, not just the treatment.** The K = 100% round-trip floor returned exactly 1.0 because the hook short-circuits at K = d_mlp. A value that is exactly the expected one deserves suspicion. The fix (`force_roundtrip`) came with a test that would fail if the short-circuit came back.
