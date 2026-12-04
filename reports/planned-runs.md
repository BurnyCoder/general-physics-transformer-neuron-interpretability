# Planned Experimental Run Matrix

**Date:** 2026-12-04  
**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, CUDA 13.4, `bfloat16` native)  
**External Storage:** `D:\AI\gphyt-interp\` (~16 GB total for checkpoints + curated Well test splits)

---

## Run Ordering Policy

Following our scientific order of work (with neuron discovery and causal steering prioritized as the first scientific experiment):
1. **Run 0**: Hardware VRAM fit benchmark (locking largest fitting model: `gphyt-XL` bf16 target vs. `gphyt-L`) + baseline MSE verification against [arXiv:2509.13805](https://arxiv.org/abs/2509.13805).
2. **Run 1A (`run1_steer` — FIRST EXPERIMENT)**: Main Model native neuron discovery & causal steering (gradient screening across all layers & 11 physical observables $\to$ Validation shortlist $\to$ Held-Out Test & zero-shot OOD steering with $M=30$ norm-matched controls, spatial localization, rollouts, and counterfactual patching).
3. **Run 1B (`run1_clean`)**: Main Model Goodfire "Already Clean" pillars + all **training-free controls** (Top-$K$ / percentile-band sparsity vs. complement, random-$K$, random-orthogonal, PCA; Cayley rotational recovery; full census + Direct Field Lens; linearized-LayerNorm subcircuits + Leiden modes; held-out detection AUROC & ablation recovery).
4. **Run 2**: Cross-scale replication across remaining official scales (`gphyt-S`, `gphyt-M`, `gphyt-L`, `gphyt-XL`) to test scale-cleanliness.
5. **Run 3**: **Trained baselines** (BatchTopK SAEs across early/mid/late layers + Sparse Linear Probes) with multi-seed (`0, 1, 2`) and hyperparameter sweeps.
6. **Run 4**: **Ablations** (zero vs. mean ablation, GELU positive vs. negative trough, additive vs. clamp steering, impulse vs. sustained rollout steering, single-neuron vs. top-5 circuit steering, optional sparsity-recovery fine-tune).

---

## Detailed Run Matrix

| Run ID | Phase | Model(s) & Precision | Target Scope | Dataset(s) & Split | Method / Intervention | Baselines & Controls | Seeds / Repeats | Primary Outputs (`results/`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **R0.1** | Sanity & Fit | `gphyt-XL` (`bf16`), `gphyt-L` (`bf16`), `gphyt-M` (`fp32`/`bf16`), `gphyt-S` (`fp32`) | Full model VRAM & latency | Synthetic + `turbulent_radiative_layer_2D` | Peak VRAM on forward+cache, 25-step rollout, grad attribution | None (locks Main Model per Preregistration §1) | 1 | `results/run0_vram_probe.json` |
| **R0.2** | Ground-Truth Verification | Main Model + `gphyt-M`, `gphyt-S` | Intact inference | `rayleigh_benard`, `shear_flow`, `euler_openBC`, `turb_rad_2D` (all splits) | 1-step MSE/NMSE/VRMSE & 10-step rollout MSE | Compare directly vs. Table 2 & Appendix Table 3 of `arXiv:2509.13805` | 1 | `results/run0_baseline_mse.json` |
| **R1A.1** | **Exp 1A (FIRST): Steering Screen** | **Main Model** (`XL` bf16 target) | All MLP neurons × 11 physical observables | Discovery (rank) $\to$ Validation (shortlist freeze) | First-order gradient causal attribution $a_n \partial\Phi/\partial a_n$ & sensitivity $|\partial\Phi/\partial a_n|\sigma_n$ + collateral ratio | Random-layer/random-neuron screening baseline | 1 | `results/run1_steering_screen_{V}.json` |
| **R1A.2** | **Exp 1A (FIRST): Causal Steering** | **Main Model** | Top frozen Validation shortlist (~15–22 neurons across observables) | **Held-Out Test** (ID + zero-shot OOD + synthetic PDE probes) | Dose-response $\alpha \in [-3\sigma, +3\sigma]$, 1-step & 10–15 step rollouts, $2\times2$ spatial patch steering, necessity ablation, counterfactual activation patching, Direct Field Lens | **$M=30$ norm-matched random neurons** + **$M=30$ norm-matched random directions** in same layer | 30 control draws | `results/run1_steering_verified_{V}.json` + rollout `.npz`/GIFs |
| **R1B.1** | Exp 1B: Sparsity & Privileged Basis | **Main Model** | All MLP layers | Discovery (thresholds) $\to$ Held-Out Test (1-step & 10-step) | Top-$K \in \{1,2,5,8,10,20,50,100\}\%$ & percentile bands `[p25..p75]` to `[p1..p99]` mean-ablation | Intact, Complement-$K$, Random-$K$, 3× Haar-Random Orthogonal $Q$-Top-$K$, PCA-Top-$K$ | 3 orthogonal seeds | `results/run1_sparsity_{V}.json` |
| **R1B.2** | Exp 1B: Rotation Recovery | **Main Model** (early/mid/late layers) | 3 representative layers | Discovery (opt) $\to$ Held-Out Test | Cayley-parameterized $R \in SO(d)$ kurtosis / Top-$K$ optimization from random orthogonal start | Random orthogonal null distribution (50 draws) | 3 init seeds | `results/run1_rotation_{V}.json` |
| **R1B.3** | Exp 1B: Full Neuron Census | **Main Model** | **All MLP neurons** (up to 163,840) | Discovery $\to$ Held-Out Test across Well datasets | Full activation stats, 25-observable correlations, tail purity, **Direct Field Lens** ($16\times16\times5$) | Matched random orthogonal directions per layer | 1 (deterministic) | `results/run1_census_{V}.npz`, `.json` |
| **R1B.4** | Exp 1B: Subcircuits & Modes | **Main Model** | Stratified 120 neurons (early/mid/late, top-corr + random) | Discovery (TF-IDF + Leiden) $\to$ Held-Out Test | Linearized-LayerNorm Taylor input attribution + downstream readers + Leiden mode count + tail narrowing | Identical pipeline on 120 matched random orthogonal directions | 1 (Leiden seed=42) | `results/run1_subcircuits_{V}.json` |
| **R1B.5** | Exp 1B: Detection & Recovery | **Main Model** | Same stratified 120 neurons | Discovery (rule fit) $\to$ Held-Out Test | Held-out Detection AUROC ($>p_{95}$ vs. same-dataset $<p_{50}$) & Causal Ablation-Damage Recovery Score | Identical rules fitted to 120 random orthogonal directions | 1 | `results/run1_eval_recovery_{V}.json` |
| **R2.1–R2.3** | Cross-Scale | `gphyt-S`, `gphyt-M`, `gphyt-L` (and `XL` if not Main) | All layers | Same Discovery/Val/Test splits | Replicate R1.1 sparsity (key $K$), R1.3 census selectivity, R1.4 mode subset, R1.6–R1.7 top steerable neurons | Same training-free controls per scale | 1–3 | `results/run2_scale_{S,M,L,XL}.json` |
| **R3.1** | Trained Baseline (SAE) | **Main Model** (and `gphyt-M` if `XL` is too wide for 8 GB full $4\times$ SAE; documented explicitly) | 3 depths: early (L~20%), mid (L~50%), late (L~85%) | Discovery (train) $\to$ Val (select) $\to$ Held-Out Test | BatchTopK SAE ($4\times$ expansion, $k=32$), live dashboard, resumable checkpoints; Goodfire near-copy fraction, unique-direction ablation, head-to-head steering vs. native neurons | Native neurons, Random orthogonal, PCA | **3 seeds (`0, 1, 2`)** | `results/run3_sae_main.json` + HF upload |
| **R3.2** | SAE Hyperparam Sweep | Same SAE target layer (mid/late) | 1 representative depth | Discovery $\to$ Val $\to$ Test | Sweep $k \in \{16, 32, 64\}$ and expansion $\in \{2\times, 4\times, 8\times\}$ | Native neurons at matched $L_0$ | 3 seeds for best | `results/run3_sae_sweep.json` |
| **R3.3** | Sparse Linear Probes | **Main Model** | Every 4th layer (residual stream & MLP) | Discovery (fit Lasso) $\to$ Held-Out Test | $L_1$-regularized probes for 10 physical observables (comparing vs. Walrus `arXiv:2606.11657`) | Best single native neuron $R^2$ vs. multi-neuron sparse probe $R^2$ | 1 | `results/run3_sparse_probes.json` |
| **R4.1** | Ablation Suite | **Main Model** | Top verified neurons & sparsity layers | Held-Out Test | (a) Zero vs. Mean ablation; (b) GELU positive tail ($a>0$) vs. negative dip ($a<0$); (c) Additive vs. Clamp steering; (d) Impulse (step-1) vs. Sustained (all-step) rollout steering; (e) Single neuron vs. Top-5 circuit steering; (f) Input finite-difference channels ablated | Main-method configuration | 1 | `results/run4_ablations.json` |
| **R4.2** | Optional Recovery Fine-Tune | `gphyt-S` (and `gphyt-M` if VRAM permits) | Top-10% sparsified model | Discovery (tiny <500-step fine-tune) $\to$ Held-Out Test | Test Goodfire's sparsity rollout-recovery finding via lightweight LoRA/weight fine-tune on Top-10% ablated network | Unfine-tuned Top-10% vs. Intact baseline | 2 seeds | `results/run4_recovery_finetune.json` |

---

## Compute Budget & Resumability Notes

- All long GPU jobs (R1.3 full census, R1.4 subcircuits, R3.1–R3.2 SAE training, R4.2 recovery fine-tune) save periodic checkpoints and per-layer/per-batch JSON progress so any interruption resumes seamlessly from the last completed unit.
- Real-time monitoring dashboard (`http://127.0.0.1:8765`) tracks loss, FVU, dead latents, L0, and steering progress during execution.
