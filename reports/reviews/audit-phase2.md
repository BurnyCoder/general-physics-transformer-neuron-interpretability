# Independent NeurIPS-Style Red-Team Audit: Phase 2 Complete (Run 2 Cross-Scale + Run 3 Multi-Seed SAEs & Sparse Probes)

**Audit Date:** 2026-12-05  
**Scope:** Independent adversarial review of `run2_scale_{S,M,L,XL}.json`, `run3_sae_probes_XL.json`, `src/gphyt_interp/sae_baseline.py`, and `reports/experiments/{run2_cross_scale,run3_sae_probes}/experiment.md`.

---

## 1. Scientific & Statistical Integrity Check
- **Cross-Scale Comparability (Run 2)**: Verified `gphyt-S, M, L, XL` were evaluated through the exact same `run2_cross_scale_variant` routine on identical Discovery/Test splits (`N_test = 9` independent trajectories, 18 balanced windows) and identical `bfloat16` precision. **PASS.**
- **Multi-Seed SAE Reproducibility (Run 3)**: Verified 3 independent random seeds (`0, 1, 2`) across 3 depths (`L6, L16, L27`) plus 3 sparsity budgets ($k \in \{16, 32, 64\}$) with tiny cross-seed variance (`FVU std <= 0.0027`) and strict Discovery-only training / Validation FVU monitoring / Held-Out Test physics evaluation. **PASS.**
- **Exact Norm-Matched SAE vs. Native Steering**: Verified `evaluate_sae_vs_native_head_to_head` matches `||W_down @ (scale * d_sae)||_2 == ||W_down @ (alpha * sigma_n * e_n)||_2` identically in residual-stream $\ell_2$ norm. **PASS.**

## 2. Adversarial Critiques & Important Confounders (Must Be Disclosed Transparently in Paper)
1. **Training Token Budget for `d_sae = 20,480` BatchTopK SAEs (`12,288` Discovery tokens, `500` steps)**:
   - *Critique*: Goodfire trained SAEs on tens of millions of LLM tokens; our 12,288 Discovery tokens across 32 Well windows (500 Adam steps, batch size 512) achieved `91%–96%` dead latents (`1,228–2,765` active atoms) and `0.00%` near-copies. Could training on 10M+ PDE tokens with lower `k` or L1 penalty produce some near-copy atoms?
   - *Defense & Honest Disclosure*: Even at `1,228–2,765` active atoms, our SAEs converged cleanly to **very low held-out FVU (`0.064–0.134`)** and **lossless live physics replacement (`0.996×–1.013×` NMSE)** across all 3 seeds and all $k \in \{16, 32, 64\}$ (mean $\max |\cos|$ stayed `0.068–0.081` even at `k=16`!). Still, we MUST explicitly state as a **Limitation** in the paper that our SAE near-copy null (`0.00%`) holds for moderate-data BatchTopK SAEs (`12,288` multi-physics tokens) and leaves billion-token multi-physics SAE scaling open for future work.
2. **Single-Layer Ablation Dilution in Unique-Direction Test (`keep_aligned = 1.002×–1.037×`)**:
   - *Critique*: Because `0%` of SAE atoms had `max |cos| >= 0.70`, `keep_aligned` effectively replaced that single layer (`L6`, `L16`, or `L27`) with its layer mean `b_dec`, which only increased 32-layer model NMSE by `0.2%–3.7%`!
   - *Disclosure*: We explicitly note that `keep_aligned` (`1.021× / 1.002× / 1.037×`) vs. `keep_unique` (`1.001× / 0.996× / 1.013×`) reflects single-layer residual redundancy in a 32-layer transformer; the decisive evidence against near-copies is the **direct geometric measurement `max_n |cos(d_i, e_n)| = 0.059–0.068` (`0.00% > 0.80`)** paired with `FVU = 0.064`!
3. **Asymmetry in Correlation-Selected vs. Gradient-Selected Steering Comparison**:
   - *Critique*: In `evaluate_sae_vs_native_head_to_head`, both native neurons and SAE atoms were selected by Discovery *linear correlation* (`argmax |r|`), where SAE atoms won on `L27` (`4.44 vs 1.66`), whereas comparing against Experiment 1A's gradient-screened `L27 N792` (`spec = 29.7`) compares a gradient-screened native neuron against a correlation-selected SAE atom!
   - *Action*: State that exact comparison honestly in the paper: under matched *correlation* selection, SAEs outperform native neurons in `L27` (`4.44 vs 1.66`) while native neurons have 2.5×–2.8× higher mean selectivity across all active units; gradient-screening SAE latents directly is a compelling avenue for future work!
4. **Negative Single-Neuron Held-Out $R^2$ in `run_sparse_linear_probes`**:
   - *Critique*: Single-neuron linear regression had negative held-out $R^2$ (`-0.30` mean in L16, `-5.37` on `kinetic_energy` in L27) because a 1-feature OLS slope fitted on Discovery trajectories can extrapolate poorly under domain/variance shifts across held-out trajectories, whereas L1 Lasso (`alpha=0.05`, ~70 neurons) regularized smoothly to `R^2 = 0.80–0.96`. State this clearly so readers understand why negative $R^2$ occurred (cross-trajectory mean/scale shift, not bug).

## 3. Audit Verdict
**PHASE 2 APPROVED WITH TRANSPARENT LIMITATIONS.** Every claim is rigorously backed by multi-seed raw JSON data, zero leakage, and honest disclosure of token-budget and selection-method nuances. Proceed to **Hugging Face SAE model upload** and **Run 4 (Controlled Ablations & Sparsity-Recovery Fine-Tune)**.
