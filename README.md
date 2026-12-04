# Native Neuron Interpretability & Causal Steering in the General Physics Transformer (GPhyT)

> **Status: Phase 1 COMPLETE on `gphyt-XL` (795.8M params) — Run 0, Experiment 1A (`H6 CONFIRMED`), and Experiment 1B (`Already-Clean` pillars audited)** — Explore the live interactive [**Neuron Atlas & Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/). Cross-Scale (`S/M/L/XL`), 3-seed BatchTopK SAEs, Ablations, and LaTeX PDF paper are running next.

## Key Empirical Highlights (Experiment 1A: Causal Single-Neuron Steering on `gphyt-XL`)

Screening all **163,840 native GELU neurons** across all 32 layers of locked Main Model **`gphyt-XL`** (`bfloat16`, 795.8M parameters, **2.334 GB peak VRAM** on RTX 5070) on In-Distribution Discovery (`rayleigh_benard` + `shear_flow`), freezing **21 distinct candidates** on Validation (zero test peeking), and evaluating on Held-Out Test + 100% Zero-Shot OOD (`turbulent_radiative_layer_2D`) + Analytical PDE counterfactual probes ([full report](reports/experiments/run1a_steering/experiment.md), [independent audit](reports/reviews/audit-exp1a.md)):

- **What Works (Positive Confirmatory Results — H6 Verified)**:
  - **4 native neurons pass ALL FIVE strict preregistered H6 criteria (`PASS_LOCAL`)**—including **two deep interior circuit neurons (`L26 N3317`, `L27 N792`)** 4–5 layers before the output!
  - **`L31 N213 -> vel_y`** ($\rho=+1.00$, $z=+15.61$ vs $M=30$ norm-matched random neurons, `100.0%` $2\times 2$ patch locality, Direct Field Lens `96%` pure `vel_y` jet) transfers **zero-shot to unseen astrophysical cooling turbulence (`turbulent_radiative_layer_2D`) at `OOD_z = +64.71`**!
  - **`L31 N445 -> vel_x`** ($\rho=+1.00$, $z=+14.80$, specificity `31.4` vs ctrl p95 `3.7`, `100.0%` locality, **`OOD_z = +30.14`**) and deep interior **`L26 N3317 -> vel_x`** ($z=-14.27$, `78.5%` locality, **`OOD_z = -10.43`**) + **`L27 N792 -> vel_y`** ($z=+13.74$, `75.3%` locality, **`OOD_z = +10.81`**).
  - **Opposing Layer-26 Vorticity Pair**: **`L26 N3787`** (`PASS_BCAST`, $\rho=+1.00$, $z=+12.37$, `49.5%` locality `4.0×`, **`OOD_z = +9.03`**, ablation $z=-81.8$) and **`L26 N886`** ($\rho=-1.00$, $z=-16.09$, `78.8%` locality, **`OOD_z = -13.48`**).
  - **Twin Layer-9 Global Simulation-Clock / $\Delta t$ Dials (`L9 N4765`, `L9 N1899`)**: Way down in Layer 9 (22 layers before output!), `L9 N4765` steers `temporal_rate` at **$z=+16.45$** vs random neurons (**$z=+14.76$** vs random dirs, **`OOD_z = +7.08`**), broadcasts domain-wide (`loc = 9.6%`), and its natural activation tracks analytical time-step stride $\Delta t \in \{1, 2, 4, 8\}$ with **exact Spearman $\rho = +1.00$**!
- **What Does Not Work / Limitations (Honest Negative Results)**:
  - **Early/mid layers (`L0–L24`) fail strict $2\times 2$ spatial confinement (`C4 >= 60%`)**: Because perturbations propagate through 8–31 downstream full spatiotemporal self-attention layers, their $2\times 2$ energy spreads globally (`6.8%–16.6%`)—revealing a sharp **Early Global Dial $\to$ Late Local Writer** depth law.
  - **Incompressible-to-compressible sign inversion**: `L24 N1574` (`abs_divergence`) fails in-distribution (`rho=-0.75, z=-0.72`) where $\nabla\cdot\mathbf{u}\approx 0$ despite firing strongly zero-shot on compressible OOD (`OOD_z = +15.89`); `L24 N1108` and `L25 N1936` invert sign between incompressible ID and compressible OOD.

![GPhyT-XL Causal Single-Neuron Steering Effect Size Across Physical Observables](reports/figures/fig_steering_summary.png)

### Visual Steering Evidence (Developed Turbulent Rayleigh–Bénard Convection)

| Strict Local Velocity Writer (`L31 N213 -> vel_y`, `OOD_z = +64.7`) | Deep Interior Vorticity Knob (`L26 N3787 -> vorticity`, `OOD_z = +9.0`) |
| :---: | :---: |
| ![L31 N213 Steering Card](reports/figures/steer_L31_N213_vel_y.png) | ![L26 N3787 Steering Card](reports/figures/steer_L26_N3787_vorticity.png) |

| Layer-9 Global Simulation Clock Dial (`L9 N4765 -> temporal_rate`, $\Delta t$ $\rho=+1.00$, `z=+16.5`) | Animated 12-Step Rollout: Base vs. Steered vs. Norm-Matched Random Ctrl |
| :---: | :---: |
| ![L9 N4765 Steering Card](reports/figures/steer_L9_N4765_temporal_rate.png) | ![L31 N213 Animated Rollout](reports/figures/steer_L31_N213_vel_y.gif) |

### Confirmatory Comparison Table (Auto-Generated from `results/run1_steering_verified_XL.json`)

| Neuron | Observable | $\rho$ | $z_{\text{rand-N}}$ ($M=30$) | $z_{\text{rand-dir}}$ ($M=30$) | Spec / Ctrl p95 | $2\times 2$ Locality | Zero-Shot OOD $z$ | H6 Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L31 N213`** | `vel_y` | +1.00 | **+15.61** | **+6.74** | 13.6 / 4.7 | **100.0%** (8.0×) | **+64.71** | **PASS (Strict Local)** |
| **`L31 N445`** | `vel_x` | +1.00 | **+14.80** | **+9.59** | 31.4 / 3.7 | **100.0%** (8.0×) | **+30.14** | **PASS (Strict Local)** |
| **`L26 N3317`** | `vel_x` | -1.00 | **-14.27** | **-13.54** | 12.1 / 7.2 | **78.5%** (6.3×) | **-10.43** | **PASS (Strict Local)** |
| **`L27 N792`** | `vel_y` | +1.00 | **+13.74** | **+12.22** | 29.7 / 15.9 | **75.3%** (6.0×) | **+10.81** | **PASS (Strict Local)** |
| **`L26 N3787`** | `vorticity` | +1.00 | **+12.37** | **+7.66** | 4.0 / 1.2 | **49.5%** (4.0×) | **+9.03** | **PASS (Deep Semi-Local)** |
| **`L9 N4765`** | `temporal_rate` | +1.00 | **+16.45** | **+14.76** | 0.7 / 0.1 | 9.6% (0.8×) | **+7.08** | Global Clock Dial (L9) |
| **`L9 N1899`** | `temporal_rate` | +1.00 | **+15.30** | **+11.60** | 0.9 / 0.1 | 10.1% (0.8×) | **+6.55** | Global Clock Dial (L9) |
| `L26 N886` | `vorticity` | -1.00 | -16.09 | -11.10 | 1.1 / 1.1 | 78.8% (6.3×) | -13.48 | Partial (tied C3 p95) |
| `L24 N1574` | `abs_divergence` | -0.75 | -0.72 | -0.83 | 0.0 / 0.1 | 16.6% (1.3×) | +15.89 | Negative (ID fail) |

### Experiment 1B Highlights: "Already Clean" Population Audit on `gphyt-XL` (All 163,840 Neurons)

Testing Goodfire's population-level cleanliness pillars across all 32 Well trajectories ([full report](reports/experiments/run1b_clean/experiment.md), [Phase-1 red-team audit](reports/reviews/audit-phase1.md)):
- **Confirmed Positive (H1 & Causal Privileged Basis Over Random Rotations)**: Retaining only **Top-20%** native neurons yields **`1.002×`** 1-step NMSE (vs. `2.278×` random orthogonal $Q$, `12.095×` random-$K$, `21.37×` complement) and **reduces 10-step rollout error to `0.386×`** (**67× better** than random orthogonal $Q$ at `25.86×`!). At **Top-10%** retained, native holds **`1.476×`** vs. **`4.160×`** for random $Q$ (9/9 trajectories, $p_{\text{adj}} = 0.0137$). Native neurons exhibit **45×–78× higher excess kurtosis** (`L0: 215.6 vs 4.7`; `L15: 10.2 vs 0.13`), beat random directions on early held-out Detection AUROC (`L6: 0.781 vs 0.625`, $p=0.00052, d=+0.574$), and reach **`41.0%`** Causal Ablation-Damage Recovery in Layer 27 (vs. `25.5%` random).
- **Important Negative / Nuanced Results (Reconciling Goodfire vs. *Murky Physics*)**: PCA beats native neurons at extreme sparsity $K \le 10\%$ (`1.021×` vs `1.476×`) due to low-rank fluid POD correlations; mean global linear correlation across all 163,840 neurons does **not** beat random directions (`0.3877` vs `0.4065`, $p=1.0$); downstream reader Gini (`0.62–0.67` vs `0.61–0.67`) and Leiden mode counts (`2.6–3.0` vs `2.7–2.8`) match random directions.

| Functional Sparsity & Privileged Basis (1-Step & Weak-Band) | 32-Layer Selectivity & Heavy-Tail Kurtosis |
| :---: | :---: |
| ![Sparsity & Privileged Basis](reports/figures/fig1_sparsity_privileged_basis.png) | ![Census & Kurtosis Depth](reports/figures/fig2_census_depth.png) |

![Subcircuits, Detection AUROC, and Causal Recovery](reports/figures/fig3_subcircuits_recovery.png)

### Run 2 Highlights: Cross-Scale Cleanliness (`gphyt-S` 8M $\to$ `M` 112M $\to$ `L` 385M $\to$ `XL` 796M)
Across a **100× parameter span** on identical held-out splits ([full report](reports/experiments/run2_cross_scale/experiment.md)):
- **Confirmed H3c (Functional Sparsity Scaling, $\rho = +1.000$)**: Top-10% degradation drops strictly monotonically from `3.365×` (`S`) $\to$ `2.290×` (`M`) $\to$ `1.585×` (`L`) $\to$ **`1.377×` (`XL`)**, and Top-20% drops from `1.608×` (`S`) to **`0.973×` (`XL`, beating intact!)**.
- **Nuanced Counter-Finding**: Random orthogonal $Q$ also improves with width (`31.42× -> 3.99×`), narrowing the *relative* `Orth-Q / Native` gap from `9.34×` (`S`) to `2.90×` (`XL`, $\rho = -1.000$), while mean linear selectivity (`0.384–0.395`) remains scale-invariant.

![Cross-Scale Cleanliness S to XL](reports/figures/fig4_cross_scale.png)

### Run 3 Highlights: Multi-Seed BatchTopK SAEs & Sparse Linear Probes (`gphyt-XL` `L6, L16, L27`)
Training **12 overcomplete BatchTopK SAEs** ($d_{\text{sae}} = 20,480$, 3 seeds $\times$ 3 depths + $k \in \{16,32,64\}$ sweep; checkpoints on [Hugging Face](https://huggingface.co/BurnyCoder/gphyt-xl-batchtopk-saes)) and **L1 Lasso Sparse Linear Probes** ([full report](reports/experiments/run3_sae_probes/experiment.md), [Phase-2 audit](reports/reviews/audit-phase2.md)):
- **Falsifies Goodfire's ~88% Near-Copy Claim in Continuum Physics (`0.00%` Near-Copies)**: Across all 12 trained SAEs, **0.00%** of active atoms match a single native neuron (`mean max |cos| = 0.059–0.068`), yet only 1,228–2,765 multi-neuron fluid-mode atoms reconstruct 5,120-D activations at **`FVU = 0.064–0.134`** and **`0.996×–1.013×`** live physics NMSE.
- **Native Neurons Beat SAEs 2.5×–2.8× on Mean Selectivity; Gradient-Screened Native Neurons Beat Correlation-Selected SAEs 6.7× on Steering**: Native neurons average `max |r| = 0.406–0.452` vs. SAE `0.145–0.180`. While correlation-selected SAEs beat correlation-selected native neurons in `L27` (`vel_y` `spec = 4.44 vs 1.66`), our Experiment 1A gradient-screened `L27 N792` achieves `spec = 29.7` (**6.7× cleaner**).
- **Distributed Linear Readout (`arXiv:2606.11657`)**: Sparse Lasso probes (`~64–95` neurons) decode held-out `vel_y` (`R² = 0.964`), `buoyancy_flux` (`0.952`), `vel_x` (`0.899`), and `vorticity` (`0.804`) far beyond any single neuron—establishing a **Distributed Readout vs. Sparse Causal Actuation** duality in physics transformers.

![BatchTopK SAEs vs Native Neurons and Sparse Linear Probes](reports/figures/fig5_sae_and_probes.png)

*(Full steering, sparsity, cross-scale, & SAE/probe tables in [reports/tables/generated_tables.md](reports/tables/generated_tables.md).)*

## Overview

Can we understand and directly steer a **Physics Foundation Model** by inspecting its **native MLP neurons**—without first decomposing the network through an auxiliary dictionary model?

This research project tests Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) thesis on the **General Physics Transformer (GPhyT)** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805); [code](https://github.com/FloWsnr/General-Physics-Transformer); [official weights](https://huggingface.co/flwi/Physics-Foundation-Model)), selecting the **largest official checkpoint that fits our local RTX 5070 8 GB GPU (`gphyt-XL` target in `bfloat16`, fallback `gphyt-L`) as our Main Model**, alongside full cross-scale evaluation across `S`, `M`, `L`, and `XL`.

### Layman's Explanation
GPhyT is an AI model trained on 1.8 terabytes of fluid and heat simulations. Show it 4 frames of a fluid moving—swirling vortices, rising thermal plumes, or supersonic shock waves—and it predicts the next frames without ever being given the physics equations. Normally, researchers treat the inside of such neural networks as a tangled black box and train extra "translator" networks (Sparse Autoencoders) to decode them. Recent research by Goodfire argued that individual neurons inside large language and vision models are already remarkably clean and specialized. Here, we test whether that holds for a **physics** foundation model—and we hunt for individual native neurons that act like physical control knobs (for example, turning vortex swirl, shock sharpness, buoyancy, or simulated time speed up or down when steered directly).

### Expert Summary & Scientific Novelty
1. **First Test of the Native-Neuron Basis Thesis on a Multi-Physics Foundation Model**: Prior physics mechanistic interpretability work—*Sparse Probes and Murky Physics* on Walrus ([Rosenfeld & Sonnewald, 2026, arXiv:2606.11657](https://arxiv.org/abs/2606.11657)), *PhysSAE* ([Patil et al., 2026, arXiv:2609.07061](https://arxiv.org/abs/2609.07061)), *SAE-NOs* ([Tolooshams et al., 2025, arXiv:2509.03738](https://arxiv.org/abs/2509.03738)), and *NQS SAE Steering* ([Qi & Earls, 2026, arXiv:2607.01336](https://arxiv.org/abs/2607.01336))—focuses on SAEs and probes. We directly benchmark GPhyT's native dense-GELU MLP neurons against **complement ablation**, **random-$K$ neurons**, **Haar-random orthogonal rotations $Q \in O(d_{\text{mlp}})$**, **PCA bases**, **BatchTopK SAEs** ([Bussmann et al., 2024, arXiv:2412.06410](https://arxiv.org/abs/2412.06410)), and **sparse linear probes**.
2. **Dense GELU + LayerNorm Adaptation**: Unlike Qwen3.6's `RMSNorm + SwiGLU` MLPs, GPhyT uses dense `LayerNorm -> Linear(d, 4d) -> GELU -> Linear(4d, d)`. We derive an exact linearized-LayerNorm first-order Taylor decomposition (including mean-centering Jacobian $P = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$) for TF-IDF + Leiden computational mode clustering, and explicitly ablate GELU's unbounded positive tail vs. bounded negative dip ($\ge -0.17$).
3. **Direct Field Lens & Objective Physical Ground Truth**: Because GPhyT decodes tokens via a linear detokenizer into $\partial X/\partial t$ integrated with Forward Euler, each neuron's write vector $W_{\text{down}}[:, n]$ projects linearly to a $16\times 16\times 5$ physical field derivative template, and neuron behavior is validated against 25 exact fluid/PDE observables rather than subjective text labels.
4. **Strict Causal Single-Neuron Steering**: Candidate steerable neurons are screened on a trajectory-disjoint Discovery split, frozen on Validation, and tested on Held-Out trajectories (plus zero-shot OOD physics `euler_multi_quadrants_openBC` and `turbulent_radiative_layer_2D`) for dose-response monotonicity, $M=30$ norm-matched random-neuron & random-direction controls, spatial patch locality, necessity ablation, and counterfactual activation patching.

---

## Architecture & Experimental Pipeline

```mermaid
flowchart TD
    D["The Well Test Splits + Synthetic PDE Probes<br/>(Rayleigh-Benard, Shear Flow, Euler OpenBC, Turb. Rad. 2D)"] --> M["Official GPhyT Model<br/>(Largest Fitting Scale: XL bf16 Target, plus S/M/L)"]
    M --> H["MLP Post-GELU Hook Engine<br/>(512 Tokens: 4x16x8 patches, d_mlp up to 5120)"]
    H --> P1["Pillar 1: Functional Sparsity & Privileged Basis<br/>Top-K / Percentile Bands vs. Complement, Random-K, Orth-Q, PCA + Cayley Rotation"]
    H --> P2["Pillar 2: Census, Subcircuits & SAE Comparison<br/>Direct Field Lens, Linearized-LN Taylor + Leiden Modes, BatchTopK SAE, Recovery Score"]
    H --> P3["Pillar 3: Causal Single-Neuron Steering<br/>Grad Screening -> Dose-Response, Spatial Patching, Counterfactual Patching, M=30 Controls"]
    P1 --> R["Raw results/ -> One-Command scripts/generate_artifacts.py"]
    P2 --> R
    P3 --> R
    R --> O["Paper (reports/paper.pdf) + Interactive GitHub Pages Neuron Atlas + HF Collection"]
```

---

## Planned Run Matrix & Hypotheses Summary

All 6 falsifiable hypotheses (**H1–H6**) and exact statistical tests (trajectory-clustered 10,000-resample paired bootstrap 95% CIs, Wilcoxon / permutation tests, Holm–Bonferroni correction) are preregistered in [reports/preregistration.md](reports/preregistration.md). Full run details are in [reports/planned-runs.md](reports/planned-runs.md).

| Phase | Run IDs | Models | Key Baselines & Controls | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Sanity & Fit** | R0.1–R0.2 | **`gphyt-XL` (`bfloat16`, 2.33 GB VRAM)** | VRAM fit lock + 3-domain MSE beating persistence (`0.085×–0.850×`) | **Done** |
| **Exp 1A (FIRST): Neuron Finding & Steering** | R1A.1–R1A.2 | **`gphyt-XL` (`bfloat16`)** | $M=30$ norm-matched random neurons & dirs, localized patching, counterfactual patching, zero-shot OOD, analytical PDEs | **Done (H6 Confirmed)** |
| **Exp 1B: Already-Clean Pillars** | R1B.1–R1B.5 | **`gphyt-XL` (`bfloat16`)** | Complement, Random-$K$, 3× Orth-$Q$, PCA, Cayley rotation, Subcircuits/Leiden modes, Recovery Score | **Done (Audited)** |
| **Cross-Scale Cleanliness** | R2.1–R2.3 | `gphyt-S`, `M`, `L`, `XL` | Per-scale training-free controls (all 4 checkpoints on disk) | **Done** |
| **Trained Baselines** | R3.1–R3.3 | `gphyt-XL` (`L6, L16, L27`) | 3-seed BatchTopK SAEs + Sparse Linear Probes + Head-to-Head Steering | **Done (Audited + HF)** |
| **Ablations & Recovery FT** | R4.1–R4.2 | `gphyt-XL` (+ `S`) | Zero vs. Mean, GELU sign, Additive vs. Clamp, Circuit vs. Single, Recovery FT | **Running Next** |

*(Quantitative results tables, side-by-side field comparisons, steering animations, and X/Twitter visual paper overview will be automatically inserted here once Run 1 completes.)*

---

## Repository Structure

- `third_party/General-Physics-Transformer/`: Vendored official GPhyT source code ([FloWsnr/General-Physics-Transformer](https://github.com/FloWsnr/General-Physics-Transformer), MIT License).
- `src/gphyt_interp/`: Modular interpretability, hook, physics-observable, subcircuit, SAE, steering, statistical, and dashboard codebase (coming in Stage 2).
- `tests/`: Pytest unit & integration tests (TDD).
- `scripts/`: CLI entry points (`run_pipeline.py`, `generate_artifacts.py`).
- `reports/`:
  - [literature-review.md](reports/literature-review.md)
  - [state-of-the-art-review.md](reports/state-of-the-art-review.md)
  - [preregistration.md](reports/preregistration.md)
  - [planned-runs.md](reports/planned-runs.md)
  - [plan.md](reports/plan.md)
  - [progress.md](reports/progress.md)
  - [experiments/experiments.md](reports/experiments/experiments.md) & [experiments/learnings.md](reports/experiments/learnings.md)
  - `reviews/`: Independent NeurIPS-style red-team audit reports.
  - `paper.pdf` & `summary.md`: Final manuscript (generated after experiments).
- `docs/`: Technical documentation ([docs/architecture.md](docs/architecture.md)).
- `results/`: Raw JSON/CSV/NPZ experimental outputs (single source of truth for every reported number).
- `site/`: Interactive GitHub Pages Neuron Atlas & Steering Playground (coming in Stage 4).

## Features & Technologies

- **Core Stack**: Python 3.12 (`uv` local `.venv`), PyTorch (CUDA 12.8, `bfloat16` support on NVIDIA RTX 5070), `einops`, `h5py`, `scipy`, `scikit-learn`, `igraph` + `leidenalg`, `huggingface-hub`.
- **Visualization & Monitoring**: `matplotlib`, `seaborn`, `imageio` (rollout GIFs/MP4s), local FastAPI real-time training/experiment dashboard, and interactive static GitHub Pages Neuron Atlas UI.
- **Reproducibility**: Strict trajectory-disjoint splits (`seed=42`), deterministic artifact regeneration (`scripts/generate_artifacts.py`), timestamped logs (`logs/`), and Hugging Face artifact archival in [BurnyCoder/gphyt-neuron-interpretability](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c).

## Installation & Setup

```powershell
# 1. Clone repository
git clone https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability.git
cd general-physics-transformer-neuron-interpretability

# 2. Configure external storage paths (recommended if C: space is tight)
Copy-Item .env.example .env
# Edit .env to set GPHYT_DATA_DIR, GPHYT_CKPT_DIR, HF_HOME

# 3. Install dependencies into local .venv via uv
uv sync

# 4. Run unit tests
uv run pytest tests/ -v
```

## To-Do Roadmap

- [x] Stage 0: Repository initialization, `uv` CUDA 12.8 setup, GPhyT vendoring, GitHub repo, Hugging Face collection.
- [x] Stage 1: Literature review, SoTA review, preregistration, planned run matrix, initial docs & README.
- [x] Stage 2: Implement modular `src/gphyt_interp/` engine, live dashboard, artifact generator, and TDD test suite; push before running models.
- [x] Stage 3A (Run 0): Download checkpoints (`S, M, L, XL`) & 32 Well trajectories; lock `gphyt-XL` (`bfloat16`, 2.33 GB peak VRAM) and verify 3-domain baseline MSE.
- [x] Stage 3B-1 (Experiment 1A): Full 32-layer steering discovery & strict H6 causal validation on `gphyt-XL` + zero-shot OOD + analytical PDEs + independent red-team audit.
- [x] Stage 3B-2 (Experiment 1B): Already-Clean pillars on `gphyt-XL` (sparsity, privileged basis, Cayley rotation, 163,840-neuron census, Taylor subcircuits & Leiden modes, held-out recovery) + Phase-1 red-team audit.
- [x] Stage 3C (Run 2): Cross-scale comparison (`S`, `M`, `L`, `XL` — 100× scale span, H3c verified).
- [x] Stage 3D (Run 3): Multi-seed BatchTopK SAE baselines (12 SAEs), Sparse Linear Probes, near-copy & unique-direction tests, Phase-2 audit, HF collection upload.
- [ ] Stage 3E (Run 4): Ablation suite & optional sparsity-recovery fine-tune.
- [ ] Stage 4: Final NeurIPS/arXiv paper (`reports/paper.pdf`), Twitter/X visual overview, interactive GitHub Pages Neuron Atlas, and final independent red-team audit.

## Key References & Prior Work Built Upon

- Wiesner, F., Wessling, M., & Baek, S. (2025). *Towards a Physics Foundation Model* (GPhyT). [arXiv:2509.13805](https://arxiv.org/abs/2509.13805) · [GitHub](https://github.com/FloWsnr/General-Physics-Transformer) · [Hugging Face](https://huggingface.co/flwi/Physics-Foundation-Model)
- Cammarata, N. (2026). *Neural Networks Are Already Clean*. Goodfire. [already-clean.goodfire.com](https://already-clean.goodfire.com/)
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an Interpretable Basis*. Goodfire. [goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
- Ohana, R., et al. (2024). *The Well: A Large-Scale Collection of Diverse Physics Simulations for Machine Learning*. [arXiv:2412.00568](https://arxiv.org/abs/2412.00568)
- Rosenfeld, K., & Sonnewald, M. (2026). *Sparse Probes and Murky Physics: A Case Study of Interpretability Challenges in a Foundation Model for Continuum Dynamics*. [arXiv:2606.11657](https://arxiv.org/abs/2606.11657)
- Patil, N. N., Eshwar, R. A., & Honnavar, G. V. (2026). *PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders*. [arXiv:2609.07061](https://arxiv.org/abs/2609.07061)
- Tolooshams, B., Shen, A., & Anandkumar, A. (2025). *Sparse Autoencoder Neural Operators: Model Recovery in Function Spaces*. [arXiv:2509.03738](https://arxiv.org/abs/2509.03738)
- Qi, Z., & Earls, C. (2026). *Mechanistic Interpretability and Causal Feature Steering of Neural Quantum States via Sparse Autoencoders*. [arXiv:2607.01336](https://arxiv.org/abs/2607.01336)
- Bussmann, B., Leask, P., & Nanda, N. (2024). *BatchTopK Sparse Autoencoders*. [arXiv:2412.06410](https://arxiv.org/abs/2412.06410)
