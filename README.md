# Native Neuron Interpretability & Causal Steering in the General Physics Transformer (GPhyT)

> **Status: Preregistered (Pre-Results)** — Literature review, state-of-the-art review, falsifiable hypotheses (H1–H6), and planned run matrix are locked and committed **before** any model inference or experimental results exist. Results, figures, steering rollouts, interactive Neuron Atlas, and the compiled arXiv/NeurIPS-style paper will populate automatically from raw `results/` files as runs execute.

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
| **Sanity & Fit** | R0.1–R0.2 | `gphyt-XL` target (fallback `L/M/S`) | VRAM fit check + MSE check vs. `arXiv:2509.13805` | In Progress |
| **Exp 1A (FIRST): Neuron Finding & Steering** | R1A.1–R1A.2 | Largest fitting scale (`XL` bf16 target) | $M=30$ norm-matched random neurons & random directions, localized patching, counterfactual patching, zero-shot OOD | Pending |
| **Exp 1B: Already-Clean Pillars** | R1B.1–R1B.5 | Largest fitting scale | Complement, Random-$K$, 3× Orth-$Q$, PCA, Cayley rotation, Subcircuits/Leiden modes, Recovery Score | Pending |
| **Cross-Scale Cleanliness** | R2.1–R2.3 | `gphyt-S`, `M`, `L`, `XL` | Per-scale training-free controls | Pending |
| **Trained Baselines** | R3.1–R3.3 | Main (+ `M`) | Multi-seed BatchTopK SAEs (early/mid/late) + Sparse Linear Probes | Pending |
| **Ablations & Recovery FT** | R4.1–R4.2 | Main (+ `S`) | Zero vs. Mean, GELU sign, Additive vs. Clamp, Circuit vs. Single, Recovery FT | Pending |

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
- [ ] Stage 2: Implement modular `src/gphyt_interp/` engine, live dashboard, artifact generator, and TDD test suite; push before running models.
- [ ] Stage 3A (Run 0): Download checkpoints & Well splits; verify RTX 5070 VRAM fit (`gphyt-XL` target) and baseline MSE vs. `arXiv:2509.13805`.
- [ ] Stage 3B (Run 1): Main Model 3-pillar interpretability + steering discovery & causal validation + independent audit.
- [ ] Stage 3C (Run 2): Cross-scale comparison (`S`, `M`, `L`, `XL`).
- [ ] Stage 3D (Run 3): Multi-seed BatchTopK SAE baselines, Sparse Linear Probes, near-copy & unique-direction tests, HF collection upload.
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
