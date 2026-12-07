# Experiments Index & Summary

**Last Updated:** 2026-12-07 (after the independent audit of 2026-12-06)
**Status:** Runs 0–4 complete. The independent audit ([`../reviews/independent-audit-2026-12-06.md`](../reviews/independent-audit-2026-12-06.md), superseding [the 2026-12-05 audit](../reviews/independent-scientific-audit-2026-12-05.md)) re-evaluated every hypothesis against the literal preregistered rule. Literal verdicts: **H1 falsified in-distribution**, **H2a supported vs. random rotations and random subsets but not vs. PCA**, **H2b supported as written (weak)**, **H3a/H3b/H5 falsified**, **H3c positive over 4 points (one-sided p = 0.0417)**, **H4 inconclusive** (SAEs undertrained), **H6 0/21 in the original run**. Run 5, the confirmatory H6 replication on fresh trajectories, is running. Paper: [`../paper.pdf`](../paper.pdf).

---

## Key Terms Explained (Layman & Technical)

- **Physics Foundation Model (GPhyT)**: A spatiotemporal Transformer trained on diverse fluid/thermal simulation movies so that, given 4 recent snapshots, it predicts subsequent frames without being explicitly given the PDEs.
- **Native MLP Neuron**: One individual scalar post-GELU hidden unit inside a Transformer block's feedforward network (`LayerNorm -> Linear -> GELU -> Linear`).
- **Functional Sparsity (Top-$K$ / Weak-Band Ablation)**: Testing whether a model stays accurate when replacing the quietest 80–95% of neuron activations with their Discovery averages while keeping only the strongest active neurons.
- **Privileged Basis & Random Orthogonal Control**: Rotating MLP hidden coordinates by a random Haar orthogonal matrix $Q \in O(d)$ (preserving Euclidean norms) and testing whether sparsity breaks relative to the native neuron axes.
- **Direct Field Lens**: Projecting each neuron's output weights $W_{\text{down}}[:, n]$ directly through GPhyT's linear patchwise `LinearDetokenizer` to see its exact $16\times 16\times 5$ derivative stamp.
- **Direct Residual-Stream Linearized-LN Subcircuits**: Linearizing `LayerNorm2` at a token's forward variance to decompose pre-activations into additive direct writes from the tokenizer, attention blocks, and earlier MLPs, then clustering profiles via Leiden communities. The first-order reconstruction error reaches 0.078 at `bfloat16`.
- **BatchTopK Sparse Autoencoder (SAE)**: An auxiliary $4\times$-overcomplete dictionary trained to reconstruct MLP activations sparsely (`k=32`), with one calibrated global inference threshold $\theta$ ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410) §3.1). It is **not** a JumpReLU SAE, whose thresholds are per latent ([Rajamanoharan et al., 2024](https://arxiv.org/abs/2407.14435)).
- **Causal Single-Neuron Steering**: Perturbing a single native neuron up or down (globally or inside a $2\times 2$ patch) during simulation and checking for monotonic, specific, spatially coherent shifts against $M=30$–$100$ residual-norm-matched random controls (the original run) or 5,119 random neurons and 7,500 random directions (the replication).
- **Literal vs. amended verdict**: "Literal" applies the preregistered rule as written (ambiguities resolved in [`../preregistration-addendum-2026-12-06.md`](../preregistration-addendum-2026-12-06.md)); "amended" is the post-hoc rule the first version used.

---

## Summary Table of Runs & Baselines

| Run ID | Model & Precision | Architecture / Basis | Objective / Task | Data Domains | Primary Metric (as first reported) | Control / Baseline Comparison | Literal verdict after audit | Report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0.1–R0.2 | `gphyt-XL` (`bf16`, 795.8M) | GPhyT-XL (32L, 163,840 GELU neurons) | VRAM lock & 4-domain baseline | `RB`, `SF`, `Euler` ($\mathbf{u}=\mathbf{m}/\rho$), OOD `TRL` | **2.334 GB** peak VRAM; `0.051× / 0.203× / 0.107× / 0.876×` model-vs-persistence MSE ratio | Persistence, `instance` norm, raw Euler momentum, unaligned axes | Done (per-channel NMSE not saved; `t0=0` windows included) | [run0](run0_vram_baseline/experiment.md) |
| R1A.1–R1A.2 | **`gphyt-XL` (`bf16`)** | Native GELU neurons (163,840) | **Causal Single-Neuron Steering (H6)** | ID (`RB+SF`, 6 test trajs) + OOD (`TRL`, 9 trajs; pilot-screened) + analytical PDEs | Amended: 3 passes (`L31 N213`†, `L31 N445`†, `L26 N3317` 60.0% loc, OOD $z=-8.95$) + 2 "broadcast" (`L26 N886/N3787`) + L9 clock units (`L9 N4765/N1899`) | $M=30$–$100$ norm-matched random neurons & directions, Shapiro–Wilk, `m=25` C5 (after an unlogged refresh from 15) | **0/21 literal passes** (C2 unattainable: min Holm p = 0.208); C2 is the only failure for `L31 N213`, `L31 N445`, `L26 N3317` | [run1a](run1a_steering/experiment.md) |
| R1B.1–R1B.5 | **`gphyt-XL` (`bf16`)** | Native GELU neurons (163,840) | Sparsity, $SO(d)$ Rotation, Census, Subcircuits, Recovery | 4 domains ($N_{\text{test}}=18$ trajs, 0 TRL in Disc/Val) | Pooled Top-20% `0.970×` 1-step / `1.606×` 10-step (vs. $Q$ `22.92×`); Top-10% `1.348×` vs. $Q$ `3.546×` ($p_{\text{adj}}=2.67\times 10^{-5}$); PCA `0.995×` / `1.225×`; H2b `0.0%` axes > 0.8; H3a null; H3b/H5 `rand20` null; median recovery `0.000` | Random-$K$, 3× Orth-$Q$, PCA, `n_null=1000` Haar, `rand20` MWU | **H1 falsified ID** (ID median 68.4×; TRL = 97.5% of pooled denominator); H2a vs. Q/Random-K ✓, vs. PCA ✗ (7/18); **H2b passes as written** (p = 1/1001); H3a ✗; H3b ✗; H5 ✗ (recovery 0.000 was a zero-fill artifact) | [run1b](run1b_clean/experiment.md) |
| R2.1–R2.3 | `S` (8M, `fp32`), `M` (112M), `L` (385M), `XL` (796M) | Native GELU neurons | Cross-scale cleanliness (H3c) | 4 domains ($N_{\text{test}}=18$) | Top-10% `3.439× -> 2.203× -> 1.690× -> 1.335×`, $\rho=+1.00$; $Q$/Nat `7.31× -> 2.56×`; Spearman `0.448 -> 0.468`, below random at every scale | Per-scale Orth-$Q$, Random-$K$, Pearson & Spearman random directions | **Positive, n = 4**: exact one-sided p = 0.0417; RB ρ = +0.4, SF ρ = +0.2 | [run2](run2_cross_scale/experiment.md) |
| R3.1–R3.3 | **`gphyt-XL` (`L6, L16, L27`)** | 12 BatchTopK SAEs (32k tokens, 1,200 steps) & 12-observable Lasso probes | Near-copy audit, density-matched selectivity, steering H2H, probes (H4) | 4 domains (0 TRL in SAE train/val) | `0.0%` near-copies (FVU `0.077–0.114` total-variance, dead `93–96%`, full-SAE `1.027–1.096×`); SAEs beat "sparsity-matched" natives `+39% / +94% / +46%`; natives win `10/15` gradient-selected steering (`4/5` in L27, `3.86 vs 1.50`); Lasso mean `R² 0.52 / 0.50 / 0.32` | Density-matched natives (all-latent density, so 14–35× sparser than live latents), gradient- and correlation-selected SAE vs. native, single-neuron $R^2$ | **Inconclusive**: correlation-selected steering 7/15 (omitted in v1); sign-test p = 0.151 for 10/15; SAEs undertrained (588–1,497 live latents); H4(ii) not run | [run3](run3_sae_probes/experiment.md) |
| R4.1–R4.2 | **`gphyt-XL` + `gphyt-S`** | Controlled ablations & recovery FT | Zero vs. mean, GELU sign, matched add vs. clamp, pairs, impulse, R4.2 FT | 4 domains ($N_{\text{test}}=18$) | GELU neg `1.181×` vs. pos `90.77×`; pair additivity `0.945` & `0.995`; impulse RB `58.2%` vs. SF `117.0%`; `GPhyT-S` FT `102.14× -> 6.57×` (`15.5×`; dense `2.36×`) | Intact dense, matched controls, wall vs. periodic BC | **Descriptive**: n = 1 trajectory per impulse, no impulse or pair null, 1 FT seed; post-hoc controls queued (`--phase audit_controls`) | [run4](run4_ablations/experiment.md) |
| R5 (audit) | **`gphyt-XL` (`bf16`)** | 7 headline native neurons | **Confirmatory H6 replication** on fresh data | 18 fresh trajectories (`RB` Ra 1e8/1e9, `SF` Re 5e4/1e5), never loaded before | All five preregistered criteria, Holm over 7 units | 5,119 random neurons (complete enumeration), 7,500 random directions, 1,000 C5 controls | **Running** (3/7 units done on 2026-12-07) | [run5](run5_h6_replication/experiment.md) |

*† `L31` 1-step locality is 100% by construction (patchwise detokenizer).*

---

## What the audit changed (2026-12-06)

- **Aggregation.** H1's pooled ratio-of-means let TRL decide the verdict. Per-trajectory medians with dataset-stratified bootstrap CIs are now reported beside it (paper Figure 7).
- **Criteria.** H6's C2/C4/C5 were loosened after the first test results; both literal and amended flags are now stored and shown.
- **Data.** The loader used every file on disk (it added an RB Ra = 1e6 file and 9 TRL files). Each phase now reads an explicit allow-list.
- **Labels.** "JumpReLU BatchTopK" → BatchTopK with a global threshold; "per-feature FVU" → total-variance FVU; "100% isolated OOD" removed.
- **Omitted analyses restored.** The correlation-selected SAE-vs-native steering comparison; exact p for H3c; the preregistered p-value rule for H2b.
- **Artifacts.** H5 recovery stored raw (no zero-fill); SAE density matching uses live latents.
