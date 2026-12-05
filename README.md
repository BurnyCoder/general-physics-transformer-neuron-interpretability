# Native Neuron Interpretability & Causal Steering in the General Physics Transformer (GPhyT)

> **Status: STUDY COMPLETE (All 6 Preregistered Phases Executed, Audited, & Published)**  
> 📄 [**Full NeurIPS/arXiv Paper (`reports/paper.pdf`)**](reports/paper.pdf) · 📋 [**Executive Summary**](reports/summary.md) · 🌐 [**Interactive Neuron Atlas & Steering Lab (GitHub Pages)**](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/) · 🤗 [**Hugging Face Collection (12 Trained SAEs + Full Atlas Dataset)**](https://huggingface.co/collections/BurnyCoder/gphyt-neuron-interpretability-6b130297d026de0a1238f04c)

Can we understand and directly steer a **Physics Foundation Model** by intervening on its **native MLP neurons**—without first training an auxiliary dictionary model?

This study tests Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, Oct 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., Nov 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) framework on the largest official **General Physics Transformer** ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805); [code](https://github.com/FloWsnr/General-Physics-Transformer); [checkpoints](https://huggingface.co/flwi/Physics-Foundation-Model)) that fits local hardware—**`GPhyT-XL` (795.81M parameters, 32 dense-GELU layers, 163,840 native neurons; 2.334 GB peak VRAM in `bfloat16`)**—alongside a **100× cross-scale sweep (`S -> M -> L -> XL`)**, **12 trained 4×-overcomplete BatchTopK Sparse Autoencoders**, **$L_1$ Lasso sparse probes**, and **controlled mechanistic ablations** across 32 trajectories from *The Well* ([Ohana et al., 2024, arXiv:2412.00568](https://arxiv.org/abs/2412.00568)), including 9 strictly isolated **zero-shot OOD** astrophysical cooling simulations (`turbulent_radiative_layer_2D`).

Our central finding reconciles Goodfire's *"Already Clean"* thesis with Rosenfeld & Sonnewald's *"Sparse Probes and Murky Physics"* critique ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657)) through a single structural asymmetry:

> **Distributed Linear Readout vs. Sparse Causal Actuation:** Bulk linear readout of continuum fluid fields is distributed across correlated, low-rank multi-neuron manifolds (where PCA beats native sparsity at $K \le 10\%$, global mean $|r|$ matches random directions, and BatchTopK SAEs have **0.0%** single-neuron near-copies). By contrast, **causal physical actuation** is sharply sparse, heavy-tailed (`45×–78×` excess kurtosis), and concentrated in individual native GELU neurons that act as zero-shot transferable fluid velocity, vorticity, and simulation-clock ($\Delta t$) control knobs.

---

## Whole-Paper Overview (X / Twitter Infographic)

![Whole-Paper Overview of GPhyT-XL Native Neuron Interpretability and Causal Steering](reports/figures/twitter_overview.png)

---

## Architecture & Experimental Methodology

![GPhyT-XL Native GELU Hook Architecture and 3-Pillar Interpretability Pipeline](reports/figures/fig0_architecture.png)

### How It Works — Plain-Language (Layman) vs. Expert Explanation

- **In Layman's Terms**: GPhyT is a giant AI trained on 1.8 terabytes of fluid and thermal physics movies. Give it 4 frames of swirling hot plumes or colliding jets, and it predicts the next frames without ever being handed Newton's or Navier–Stokes equations. Most AI interpretability studies assume the inside of such a network is an unreadable soup and train a separate "translator" model (a Sparse Autoencoder) to decode it. Here, we look straight at GPhyT's **own built-in neurons**. We find that while *reading out* a smooth fluid field takes a committee of ~70 neurons working together, *steering* the simulation works with individual native neurons acting like physical dials—pushing a single neuron turns up an upward fluid jet, spins up local vortices, or speeds up the simulation's internal clock, even on completely unseen astrophysics simulations! Even more surprisingly, muting **80% of all neurons** across all 32 layers actually **cuts 10-step simulation drift by 61%** (`0.386×` intact error) by damping runaway convective noise.
- **In Expert Terms & Scientific Novelty**:
  1. **First Native-Basis Benchmark on a Multi-Physics Foundation Model**: Extends Goodfire's native-neuron methodology beyond LLMs/vision to a 796M spatiotemporal PDE transformer, directly comparing dense-GELU neurons against **complement ablation**, **random-$K$**, **Haar-random orthogonal rotations $Q \in O(d_{\text{mlp}})$**, **PCA/POD bases**, **Cayley rotational recovery**, **12 multi-seed BatchTopK SAEs** ([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)), and **$L_1$ sparse probes** ([Rosenfeld & Sonnewald, 2026](https://arxiv.org/abs/2606.11657)).
  2. **Dense GELU + Linearized-LayerNorm Adaptation**: Because GPhyT uses dense `LayerNorm -> Linear(d, 4d) -> GELU -> Linear(4d, d)` (not gated `RMSNorm + SwiGLU`), we derive an exact linearized-LayerNorm first-order Taylor decomposition including the mean-centering projector $P = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$ (`<1e-5` residual) for Leiden subcircuit clustering, and explicitly isolate GELU's positive tail ($a > 0$) vs. negative trough ($a < 0$).
  3. **Direct Field Lens & Objective PDE Ground Truth**: GPhyT's linear detokenizer (`LinearDetokenizer`) predicts $\partial X / \partial t$ integrated via Forward Euler, so every neuron's output weight $W_{\text{down}}[:, n]$ maps linearly into a $16\times 16\times 5$ physical field derivative stamp—validated against exact Navier–Stokes/Euler observables (`vel_x`, `vel_y`, `vorticity`, `enstrophy`, `buoyancy_flux`, `abs_divergence`, `shock_index`, `temporal_rate`) and synthetic analytical PDEs rather than subjective text descriptions.
  4. **Leakage-Free Preregistered Causal Verification**: All 6 hypotheses (`H1–H6`) and controls were locked in [reports/preregistration.md](reports/preregistration.md) before Run 0. Steering candidates were screened on Discovery, frozen on Validation (21 neurons), and evaluated on trajectory-disjoint Held-Out Test + strictly isolated zero-shot OOD (`turbulent_radiative_layer_2D`) against $M=30$ norm-matched random neurons & $M=30$ random directions with Holm–Bonferroni correction.

---

## Highlights: What Works vs. What Doesn't (Positive & Negative Results)

### Where Native Neurons Beat Baselines & Controls (Positive Results)
- **Strict Causal Single-Neuron Steering (`H6` Confirmed)**: **20/21** frozen candidates steer monotonically (`|\rho| = 1.00`), and **4 neurons pass all 5 strict local H6 criteria** (`PASS_LOCAL`)—including two deep interior neurons 4–5 layers before the output:
  - `L31 N213 -> vel_y`: $z = +15.61$ vs. random neurons, `100.0%` $2\times 2$ patch locality (`8.0×` enrichment), Direct Field Lens `96%` pure `vel_y` Gaussian stamp, **zero-shot OOD `z = +64.71`** (OOD specificity `94.1`).
  - `L31 N445 -> vel_x`: $z = +14.80$, `100.0%` locality, **OOD `z = +30.14`**.
  - `L26 N3317 -> vel_x` & `L27 N792 -> vel_y`: deep interior actuators with `78.5%` / `75.3%` locality, $z = -14.27 / +13.74$, and **OOD specificity `138.8`** on `L27 N792`.
  - **Deep Opposing Vorticity Pair**: `L26 N3787` ($z=+12.37$, `OOD z=+9.03`, `49.5%` locality) & `L26 N886` ($z=-16.09$, `OOD z=-13.48`, `78.8%` locality) compose linearly with **additivity `1.040`**.
  - **Twin Layer-9 Global Simulation-Clock ($\Delta t$) Dials**: `L9 N4765` ($z=+16.45$, `OOD z=+7.08`) & `L9 N1899` ($z=+15.30$, `OOD z=+6.55`) broadcast domain-wide (`9.6–10.1%`), naturally track analytical time-step stride $\Delta t \in \{1,2,4,8\}$ with **exact $\rho = +1.00 / -1.00$**, and compose linearly (**additivity `0.980`**).
- **Physical Momentum Conservation & Clamping Robustness (Run 4)**: A single `t=1` impulse on `L31 N213` (`+0.01076`) retains **95.8% of injected momentum** across 9 untouched autoregressive steps (`+0.01031` at `t=10`), whereas sustained steering acts as a continuous body force (`+0.08014`). Hard scalar clamping preserves $\rho = +1.00$ on all 4 tested knobs (`|z| ∈ [4.30, 27.70]`).
- **Functional Sparsity, Rollout Stabilization, & 100× Scale Law (`H1` & `H3c` Confirmed)**:
  - Retaining only **Top-20%** native activations (ablating 80% across all 32 layers) keeps 1-step NMSE intact (**`1.002×`** vs. `2.278×` Orth-$Q$, `12.095×` Random-$K$, `21.37×` Complement) and **reduces 10-step rollout NMSE to `0.386×`** (**67× better** than Orth-$Q$ at `25.86×`, collapsing rollout error std `6×` from `0.258` to `0.043` by damping convective drift).
  - Retaining **Top-10%** yields **`1.476×`** (passing $\le 1.5\times$) vs. Orth-$Q$ **`4.160×`** (unanimous 9/9 trajectories, Holm $p_{\text{adj}} = 0.0137$).
  - Across `100×` parameters (`S 8M -> M 112M -> L 385M -> XL 796M`), Top-10% drops strictly monotonically **`3.365× -> 2.290× -> 1.585× -> 1.377×`** ($\rho = +1.000$).
  - **GELU Positive Tail Carries >99% of Compute**: Removing the negative trough ($a < 0$) costs only **`1.1245×`**, whereas removing the positive tail ($a > 0$) explodes error to **`136.78×`**.
  - **R4.2 Top-10% Recovery Fine-Tune (`GPhyT-S`, 120 steps)**: Slashes Top-10% 10-step rollout error from **`41.49× -> 1.138×`** (**36.5× recovery**) and 1-step error from `3.577× -> 1.374×`.
- **Heavy Tails, Early Detection, & Late Causal Recovery**: Native activations show **`45×–78×`** higher excess kurtosis (`L0: 215.6 vs 4.7`), beat random directions on `L6` held-out 2-observable rule AUROC (`0.781 vs 0.625`, $p=0.00052$), achieve **`41.0%`** ablation-damage recovery in `L27`, maintain **`2.5×–2.8×`** higher mean physical selectivity than BatchTopK SAE atoms (`0.406–0.452` vs. `0.145–0.180`), and gradient-screened `L27 N792` beats the best L27 SAE atom by **`6.7×`** in steering specificity (`29.7 vs 4.44`).

### Where Native Neurons Lose or Fail Hypotheses (Honest Negative Results)
- **PCA Beats Native Neurons at Extreme Sparsity $K \le 10\%$ (`H2a` Split)**: PCA achieves **`1.179×`** (Top-5%) and **`1.021×`** (Top-10%) vs. native `3.505×` and `1.476×`, proving correlated low-rank POD fluid representations.
- **0.0% SAE Near-Copies Falsifies Goodfire's ~88% Near-Copy Claim (`H4` Falsified)**: Across all 12 trained BatchTopK SAEs (`FVU = 0.064–0.134`, lossless `0.996×–1.013×` physics NMSE), **0.00%** of active atoms match any single native neuron (`max |cos| > 0.80`; mean `0.059–0.068`). SAE atoms learn compact multi-neuron fluid modes instead of neuron copies.
- **Global Mean Linear Selectivity, Reader Gini, & Leiden Modes Are Null (`H3a/b` Falsified)**: Across all 163,840 neurons, mean peak $|r|$ is `0.3877` vs. `0.4065` random ($p = 1.0$); downstream reader Gini (`0.621–0.668`) and Leiden mode counts (`2.6–3.0`) match random directions ($p > 0.14$); Cayley rotational recovery is weak (`0.268–0.270` vs. null `0.240`, null in `L27`).
- **Distributed Linear Readout (`arXiv:2606.11657`)**: $L_1$ Lasso probes reach `R² = 0.80–0.96` in `L16` using `~64–95` neurons where single neurons fail (`vorticity`: `0.804` probe vs. `0.077` single neuron).
- **Depth-of-Locality Transition & Compressible OOD Sign Flips**: Early/mid layers (`L0–L25`) broadcast domain-wide (`loc = 6.8–16.6%`, failing strict $2\times 2$ confinement), and incompressible-trained divergence neurons can fail ID or invert sign on compressible OOD (`L24 N1574`: ID $z=-0.72$, OOD $z=+15.89$).

---

## Visual Input/Output Comparisons (Model Outputs vs. Ground Truth & Random Controls)

Every steering card below compares the **Ground-Truth / Intact Baseline**, **Steered Model Output ($\alpha = +2\sigma$)**, **Steered − Base Field Difference**, **Norm-Matched Random Neuron Control**, **Direct Field Lens Stamp**, and **Monotonic Dose-Response Curve** on developed turbulent Rayleigh–Bénard convection:

| Strict Local Velocity Writer (`L31 N213 -> vel_y`, `OOD_z = +64.7`) | Deep Interior Vorticity Knob (`L26 N3787 -> vorticity`, `OOD_z = +9.0`) |
| :---: | :---: |
| ![L31 N213 Steering Card](reports/figures/steer_L31_N213_vel_y.png) | ![L26 N3787 Steering Card](reports/figures/steer_L26_N3787_vorticity.png) |

| Layer-9 Global Simulation Clock Dial (`L9 N4765 -> temporal_rate`, $\Delta t$ $\rho=+1.00$, `z=+16.5`) | Animated 12-Step Rollout: Base vs. Steered vs. Norm-Matched Random Ctrl |
| :---: | :---: |
| ![L9 N4765 Steering Card](reports/figures/steer_L9_N4765_temporal_rate.png) | ![L31 N213 Animated Rollout](reports/figures/steer_L31_N213_vel_y.gif) |

### Quantitative Result Figures (All Auto-Generated from Raw `results/`)

| Experiment 1A: 21-Neuron Causal Steering Atlas | Experiment 1B: Sparsity & Privileged Basis (Top-$K$ & Weak-Band) |
| :---: | :---: |
| ![Steering Summary](reports/figures/fig_steering_summary.png) | ![Sparsity & Privileged Basis](reports/figures/fig1_sparsity_privileged_basis.png) |

| Experiment 1B: 32-Layer Selectivity & Heavy-Tail Kurtosis | Experiment 1B: Subcircuits, AUROC, & Causal Recovery |
| :---: | :---: |
| ![Census & Kurtosis Depth](reports/figures/fig2_census_depth.png) | ![Subcircuits & Recovery](reports/figures/fig3_subcircuits_recovery.png) |

| Run 2: 100× Cross-Scale Cleanliness (`S -> M -> L -> XL`) | Run 3: 12 BatchTopK SAEs vs. Native Neurons & Lasso Probes |
| :---: | :---: |
| ![Cross-Scale Cleanliness](reports/figures/fig4_cross_scale.png) | ![BatchTopK SAEs & Probes](reports/figures/fig5_sae_and_probes.png) |

![Run 4 Controlled Ablations, Momentum Conservation, and Recovery Fine-Tuning](reports/figures/fig6_ablations_and_recovery.png)

---

## Side-by-Side Evaluation Tables (Single Source of Truth: `results/*.json`)

### 1. Headline Causal Single-Neuron Steering (`GPhyT-XL`, Exp 1A — Full 21-Neuron Table in [`generated_tables.md`](reports/tables/generated_tables.md))

| Neuron | Observable | $\rho$ | $z_{\text{rand-N}}$ ($M=30$) | $z_{\text{rand-dir}}$ ($M=30$) | $p_t$ (Holm) | $2\times 2$ Locality | Zero-Shot OOD $z$ | H6 Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L31 N213`** | `vel_y` | +1.00 | **+15.61** | **+6.74** | `3.49e-14` | **100.0%** (8.0×) | **+64.71** | **PASS (Strict Local)** |
| **`L31 N445`** | `vel_x` | +1.00 | **+14.80** | **+9.59** | `1.23e-13` | **100.0%** (8.0×) | **+30.14** | **PASS (Strict Local)** |
| **`L26 N3317`** | `vel_x` | -1.00 | **-14.27** | **-13.54** | `2.92e-13` | **78.5%** (6.3×) | **-10.43** | **PASS (Strict Local)** |
| **`L27 N792`** | `vel_y` | +1.00 | **+13.74** | **+12.22** | `7.14e-13` | **75.3%** (6.0×) | **+10.81** | **PASS (Strict Local)** |
| **`L26 N3787`** | `vorticity` | +1.00 | **+12.37** | **+7.66** | `9.07e-12` | **49.5%** (4.0×) | **+9.03** | **PASS (Deep Broadcast)** |
| **`L9 N4765`** | `temporal_rate` | +1.00 | **+16.45** | **+14.76** | `9.86e-15` | 9.6% (0.8×) | **+7.08** | Global Clock Dial ($\Delta t$ $\rho=+1.0$) |
| **`L9 N1899`** | `temporal_rate` | +1.00 | **+15.30** | **+11.60** | `5.55e-14` | 10.1% (0.8×) | **+6.55** | Global Clock Dial ($\Delta t$ $\rho=-1.0$) |
| `L26 N886` | `vorticity` | -1.00 | -16.09 | -11.10 | `1.67e-14` | 78.8% (6.3×) | -13.48 | Partial (tied C3 p95) |
| `L24 N1574` | `abs_divergence` | -0.75 | -0.72 | -0.83 | `4.82e-01` | 16.6% (1.3×) | +15.89 | Negative (ID fail) |

### 2. Functional Sparsity & Privileged Basis (`GPhyT-XL`, Held-Out NMSE / Intact)

| Regime | Native Top-$K$ | Random Orth $Q$ | PCA Basis | Random-$K$ | Complement | Holm $p_{\text{adj}}$ ($Q$ vs Native) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Step Top-5%** (95% ablated) | **3.505×** | 7.788× | *1.179×* | 76.901× | 3.11× | `0.01367` |
| **1-Step Top-10%** (90% ablated) | **1.476×** | 4.160× | *1.021×* | 32.425× | 6.44× | `0.01367` |
| **1-Step Top-20%** (80% ablated) | **1.002×** | 2.278× | 0.996× | 12.095× | 21.37× | `0.01367` |
| **10-Step Rollout Top-20%** ($n=6$) | **0.386×** | 25.857× | 0.692× | 9,789× | — | $W=21, r=1.00$ |

### 3. Cross-Scale (`S -> XL`), BatchTopK SAEs (3 Seeds), & Controlled Ablations

| Benchmark / Ablation | Native / Treatment | Baseline / Control | Key Result |
| :--- | :---: | :---: | :--- |
| **Cross-Scale Top-10% (`S -> M -> L -> XL`)** | `3.365× -> 2.290× -> 1.585× -> 1.377×` | Orth-$Q$: `31.42× -> 3.99×` | Monotonic $\rho = +1.000$ (H3c Confirmed); $Q$/Nat narrows `9.34× -> 2.90×` |
| **BatchTopK SAEs (`L6 / L16 / L27`, 3 seeds)** | Native mean `\|r\|`: `0.406 / 0.410 / 0.452` | SAE mean `\|r\|`: `0.145 / 0.151 / 0.180` | **0.0% near-copies** (`val FVU 0.064–0.134`), Native `2.5–2.8×` more selective |
| **$L_1$ Lasso Sparse Probes (`L16`)** | Multi-neuron (~64–95 units): `R² = 0.80–0.96` | Single neuron `vorticity`: `R² = 0.077` | Confirms distributed linear readout (`arXiv:2606.11657`) |
| **GELU Sign Split (`GPhyT-XL`)** | Remove negative trough ($a < 0$): **`1.1245×`** | Remove positive tail ($a > 0$): `136.78×` | Positive tail carries `>99%` of functional compute |
| **Zero vs. Mean Ablation (Top-10%)** | Native Zero-Abl: **`3.018×`** (Mean: `1.377×`) | Orth-$Q$ Zero-Abl: `12.845×` | Native retains `4.26×` privilege under zero-ablation |
| **R4.2 Top-10% Recovery FT (`GPhyT-S`, 120 steps)** | Post-FT 10-step rollout: **`1.138×`** | Pre-FT 10-step rollout: `41.49×` | **36.5× rollout recovery** (`1-step 3.577× -> 1.374×`) |

---

## Data Flow When You Run the Project

```mermaid
flowchart LR
    A["Well HDF5 Splits + Analytical PDEs<br/>(32 trajs: RB, SF, Zero-Shot OOD TRL)"] --> B["GPhyT Checkpoints<br/>(XL bf16 Main + S/M/L)"]
    B --> C["src/gphyt_interp/hooks.py<br/>(Post-GELU 512x5120 Hook Engine)"]
    C --> D["scripts/run_pipeline.py<br/>(run0, run1_steer, run1_clean, run2, run3, run4)"]
    D --> E["results/*.json & *.npz<br/>(Single Source of Truth)"]
    D --> F["FastAPI Live Dashboard<br/>(http://127.0.0.1:8765)"]
    E --> G["scripts/generate_artifacts.py<br/>(One-Command Deterministic Build)"]
    G --> H["reports/paper.pdf + figures/ + tables/<br/>& site/ Interactive Neuron Atlas"]
```

1. **Data & Model Loading (`data_loader.py`, `model_loader.py`)**: Streams trajectory-disjoint Discovery/Validation/Test windows (`4×256×128×5`) with `zscore` normalization and canonical axis alignment into `GPhyT` (`bfloat16`).
2. **Hook & Attribution Engine (`hooks.py`, `observables.py`, `steering.py`)**: Intercepts post-GELU MLP activations across all 32 blocks to run Top-$K$/weak-band/Orth-$Q$/PCA interventions, Direct Field Lens projection, exact gradient screening, and localized/global steering with $M=30$ controls.
3. **Training, Probing, & Ablations (`sae_baseline.py`, `subcircuits.py`, `eval_descriptions.py`, `experiments.py`)**: Trains multi-seed BatchTopK SAEs, fits $L_1$ Lasso probes, computes linearized-LN Taylor + Leiden subcircuits, and runs R4.2 recovery fine-tuning while streaming live metrics to `dashboard.py`.
4. **One-Command Artifact Regeneration (`scripts/generate_artifacts.py`)**: Reads raw `results/*.json` & `.npz` (zero hand-typed numbers) to rebuild every PNG, rollout GIF, Markdown/LaTeX table, inline LaTeX macro (`generated_macros.tex`), and interactive web bundle (`site/data/atlas_summary.json`).

---

## Installation, Setup, & Full Reproduction

### Prerequisites
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/), CUDA-capable GPU (tested on NVIDIA GeForce RTX 5070 Laptop 8 GB VRAM, PyTorch 2.11 + CUDA 12.8; total end-to-end runtime across all 6 phases `< 2.5 hours`), optional MiKTeX/TeX Live (`pdflatex`) to recompile `reports/paper.pdf`.

### Quickstart

```powershell
# 1. Clone repository
git clone https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability.git
cd general-physics-transformer-neuron-interpretability

# 2. Configure local storage paths (recommended if C: space is tight)
Copy-Item .env.example .env
# Edit .env to set GPHYT_DATA_DIR, GPHYT_CKPT_DIR, HF_HOME

# 3. Install pinned dependencies into local .venv
uv sync

# 4. Run unit & integration test suite (13 tests) + lint check
uv run pytest -q
uv run ruff check --select F src scripts tests

# 5. Regenerate ALL figures, GIFs, Markdown/LaTeX tables, macros, & web atlas from raw results/
uv run python scripts/generate_artifacts.py

# 6. (Optional) Re-run individual experimental phases on GPU (live dashboard via --phase dashboard)
uv run python scripts/run_pipeline.py --phase run0
uv run python scripts/run_pipeline.py --phase run1_steer --variant XL
uv run python scripts/run_pipeline.py --phase run1_clean --variant XL
uv run python scripts/run_pipeline.py --phase run2
uv run python scripts/run_pipeline.py --phase run3 --variant XL
uv run python scripts/run_pipeline.py --phase run4 --variant XL

# 7. (Optional) Recompile LaTeX paper from deterministic macros & tables
Push-Location reports; pdflatex -interaction=nonstopmode paper.tex; pdflatex -interaction=nonstopmode paper.tex; Pop-Location
```

---

## Repository Structure & Features

- **`src/gphyt_interp/`**: Modular library (`config.py`, `data_loader.py`, `model_loader.py`, `hooks.py`, `observables.py`, `sparsity.py`, `census.py`, `subcircuits.py`, `eval_descriptions.py`, `steering.py`, `sae_baseline.py`, `experiments.py`, `pipeline.py`, `stats.py`, `dashboard.py`, `logging_utils.py`).
- **`scripts/`**: Single CLI orchestrator (`run_pipeline.py`), deterministic artifact/macro/table/GIF builder (`generate_artifacts.py`), and checkpoint/Well downloader (`fast_download.py`).
- **`third_party/General-Physics-Transformer/`**: Vendored official GPhyT architecture ([MIT License](https://github.com/FloWsnr/General-Physics-Transformer)).
- **`reports/`**: Full manuscript ([`paper.pdf`](reports/paper.pdf), [`paper.tex`](reports/paper.tex)), [`summary.md`](reports/summary.md), [`literature-review.md`](reports/literature-review.md), [`state-of-the-art-review.md`](reports/state-of-the-art-review.md), locked [`preregistration.md`](reports/preregistration.md), [`planned-runs.md`](reports/planned-runs.md), experiment reports (`reports/experiments/`), independent NeurIPS-style red-team audits (`reports/reviews/`), auto-generated figures (`reports/figures/`) & tables (`reports/tables/`).
- **`docs/`**: Technical architecture and methodology docs ([`docs/architecture.md`](docs/architecture.md)).
- **`site/`**: Deployed interactive static GitHub Pages Neuron Atlas & Steering Lab.
- **`results/`**: Raw JSON & NPZ outputs (single source of truth).
- **Technologies**: Python 3.12 (`uv`), PyTorch 2.11 (CUDA 12.8, `bfloat16`), `einops`, `h5py`, `scipy`, `scikit-learn`, `igraph` + `leidenalg`, `matplotlib`, `imageio`, `FastAPI` + `uvicorn`, `huggingface-hub`, LaTeX (`pdflatex`).

---

## Completed Milestones & Next-Steps Roadmap

- [x] **Stages 0–2**: Repo scaffolding, literature & SoTA reviews, locked preregistration (`H1–H6`), modular `src/gphyt_interp/` engine, TDD test suite (`13/13` passing), live dashboard.
- [x] **Run 0**: Locked `GPhyT-XL` (`bfloat16`, `2.334 GB` peak VRAM) + 3-domain baseline MSE across 32 real Well trajectories.
- [x] **Experiment 1A (H6 Confirmed)**: Screened all 163,840 neurons, validated 21 frozen candidates (`4` strict local passes, deep opposing vorticity pair, twin Layer-9 $\Delta t$ clock dials, zero-shot OOD up to `z=+64.71`).
- [x] **Experiment 1B (Already-Clean Audit)**: Top-$K$/weak-band sparsity (`0.386×` 10-step stabilization), Orth-$Q$/PCA controls, Cayley rotation, 163,840-neuron census, linearized-LN subcircuits/Leiden modes, AUROC & recovery.
- [x] **Run 2 (H3c Confirmed)**: 100× cross-scale sweep (`S -> M -> L -> XL`, monotonic sparsity $\rho = +1.000$).
- [x] **Run 3 (H4 Audited + HF Upload)**: 12 multi-seed BatchTopK SAEs (`0.0%` near-copies, uploaded to Hugging Face) + $L_1$ Lasso sparse probes (`R² = 0.80–0.96`).
- [x] **Run 4**: Zero vs. mean ablation, GELU positive tail vs. negative trough, hard clamping, pair circuits, `95.8%` impulse momentum conservation, and `GPhyT-S` R4.2 Top-10% recovery fine-tune (`41.49× -> 1.138×`).
- [x] **Stage 4**: Full NeurIPS/arXiv PDF paper (`reports/paper.pdf`), X/Twitter overview visual, interactive GitHub Pages Neuron Atlas, Hugging Face collection archival, and final independent red-team audit.
- [ ] **Future Work 1**: Extend steering & SAE benchmarks to compressible shockwave domains (`euler_multi_quadrants_openBC`) and 3D turbulence models.
- [ ] **Future Work 2**: Scale Top-10% sparsity-recovery fine-tuning (R4.2) directly to `GPhyT-XL` via QLoRA/LoRA for fast sparse physics inference.
- [ ] **Future Work 3**: Investigate multi-layer attention + MLP circuits driving the Layer-9 $\Delta t$ clock dials and Layer-26 vorticity actuators.

---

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
- Gao, L., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
- Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. [Transformer Circuits](https://transformer-circuits.pub/2023/monosemantic-features)
- Elhage, N., et al. (2022). *Toy Models of Superposition*. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
- Lones, M. A. (2021). *How to Avoid Machine Learning Pitfalls*. [arXiv:2108.02497](https://arxiv.org/abs/2108.02497)
- Lipton, Z. C., & Steinhardt, J. (2018). *Troubling Trends in Machine Learning Scholarship*. [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)
