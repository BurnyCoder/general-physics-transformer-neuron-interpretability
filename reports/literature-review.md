# Literature Review: Native Neuron Interpretability and Causal Steering in Physics Foundation Models

**Date:** 2026-12-04  
**Project:** Native Neuron Interpretability and Causal Steering on the General Physics Transformer (GPhyT)

---

## 1. Research Domain and Guiding Question

This review surveys three converging research threads relevant to understanding the internal mechanisms of the **General Physics Transformer (GPhyT)**:

1. **Multi-physics neural surrogates and Physics Foundation Models (PFMs)** trained to infer governing partial differential equation (PDE) dynamics in context.
2. **Native neuron interpretability vs. dictionary learning (Sparse Autoencoders / superposition)**—specifically the October–November 2026 Goodfire research program arguing that native MLP neurons form a sparse, privileged, concisely describable computational basis.
3. **Mechanistic interpretability of scientific and physics neural networks**, including recent 2025–2026 studies applying sparse probes and Sparse Autoencoders (SAEs) to continuum-dynamics foundation models, PINNs, neural operators, and neural quantum states.

Our central scientific question is whether Goodfire's *"Neural Networks Are Already Clean"* / *"Neurons as an Interpretable Basis"* findings—originally established on SwiGLU large language models and ImageNet vision architectures—transfer to a **dense-GELU spatiotemporal Physics Foundation Model (GPhyT)**, and whether individual native MLP neurons can be causally steered to produce coherent, physically verifiable interventions on fluid dynamics simulations.

---

## 2. Physics Foundation Models and the General Physics Transformer (GPhyT)

### 2.1 From Specialized Surrogates to In-Context Multi-Physics Models
Classical scientific ML surrogates—such as Physics-Informed Neural Networks (PINNs; [Raissi et al., 2019](https://doi.org/10.1016/j.jcp.2018.10.045)), Fourier Neural Operators (FNOs; [Li et al., 2020](https://arxiv.org/abs/2010.08895); [Kovachki et al., 2023](https://arxiv.org/abs/2108.08481)), DeepONets ([Lu et al., 2021](https://doi.org/10.1038/s42256-021-00302-5)), and Physics-Aware Recurrent Convolutions (PARCv2; [Nguyen et al., 2024](https://proceedings.mlr.press/v235/nguyen24b.html))—generally train a separate model per PDE family or require fine-tuning to transfer across regimes ([Subramanian et al., 2023](https://arxiv.org/abs/2306.00258); [McCabe et al., 2024, MPP](https://arxiv.org/abs/2310.02994)). Large curated multi-physics benchmarks such as **The Well** ([Ohana et al., 2024, arXiv:2412.00568](https://arxiv.org/abs/2412.00568)) catalyzed truly multi-domain continuum-dynamics foundation models.

### 2.2 GPhyT Architecture and Properties ([Wiesner, Gray, Wessling & Baek, 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805))
Wiesner, Gray, Wessling, and Baek introduced **GPhyT** (*"Towards a Physics Foundation Model"*; [code: FloWsnr/General-Physics-Transformer](https://github.com/FloWsnr/General-Physics-Transformer); [weights: flwi/Physics-Foundation-Model](https://huggingface.co/flwi/Physics-Foundation-Model)), trained on 1.8 TB (~2.4M snapshots) spanning fluid-solid interactions, incompressible Navier–Stokes shear flow, compressible Euler shock waves, thermal Rayleigh–Bénard convection, heat exchange, and two-phase flows. Inspection of the official implementation (`gphyt/models/transformer/model.py`, `attention.py`, `derivatives.py`, `model_specs.py`) establishes exact architectural facts critical for mechanistic interpretability:

- **Input Representation & In-Context Physics Prompt**: Four consecutive snapshots $X \in \mathbb{R}^{B \times 4 \times 256 \times 128 \times 5}$ containing 5 unified physical channels `(pressure, density, temperature, vel_x, vel_y)` (absent fields zero-filled per dataset in `DATASET_FIELDS`, normalized per dataset/sample). Second-order central finite differences $(\partial_t X, \partial_h X, \partial_w X)$ are concatenated along the channel axis, giving $20$ input channels.
- **Tubelet Tokenization & Sequence Length**: A single linear 3D projection (`LinearTokenizer`) with non-overlapping patch size $(1, 16, 16)$ produces exactly $T_p \times H_p \times W_p = 4 \times 16 \times 8 = 512$ spatiotemporal tokens, augmented with learned absolute positional embeddings (`AbsPositionalEmbedding`).
- **Pre-LN Spatiotemporal Transformer with Dense GELU MLPs**: Each `AttentionBlock` applies pre-norm full spatiotemporal self-attention (`LayerNorm -> SpatioTemporalAttention`) and a dense 4×-expansion GELU MLP (`LayerNorm -> Linear(d, 4d) -> GELU -> Linear(4d, d)`). Unlike gated SwiGLU LLMs, GPhyT MLPs have no gating branch.
- **Linear Detokenizer & Forward Euler Integration**: A linear projection (`LinearDetokenizer`) maps the final 512 tokens back to $\partial X / \partial t \in \mathbb{R}^{B \times 4 \times 256 \times 128 \times 5}$, and `PhysicsTransformer.forward` outputs $X_{t_4+1} = (X + \text{differentiate}(X))_{:, -1:}$.
- **Four Pretrained Scales** (`model_specs.py`):
  - `GPT_S`: $d=192, d_{\text{mlp}}=768$, 12 layers (9,216 MLP neurons; 30.6 MB).
  - `GPT_M`: $d=768, d_{\text{mlp}}=3072$, 12 layers (36,864 MLP neurons; 425.8 MB).
  - `GPT_L`: $d=1024, d_{\text{mlp}}=4096$, 24 layers (98,304 MLP neurons; 1.47 GB).
  - `GPT_XL`: $d=1280, d_{\text{mlp}}=5120$, 32 layers (163,840 MLP neurons; 3.04 GB).
- **In-Context Adaptation & Rollouts**: Trained with variable time-step strides $\Delta t \in [1, 8]$ and per-dataset normalization, GPhyT must infer both governing physics and effective time-step scale purely from the 4-frame prompt. It achieves up to 29× lower median MSE than FNO-M, zero-shot generalization to unseen boundary conditions (`euler_multi_quadrants_openBC`) and unseen physics (`turbulent_radiative_layer_2D`, supersonic bow shocks), and stable 50-step autoregressive rollouts.

---

## 3. Native Neuron Interpretability, Superposition, and Privileged Bases

### 3.1 From Early Neuron Dissection to the Superposition Paradigm
Early interpretability studies showed that individual units often align with recognizable visual or linguistic concepts ([Le et al., 2012](https://arxiv.org/abs/1112.6209); [Zeiler & Fergus, 2014](https://arxiv.org/abs/1311.2901); [Bau et al., 2017](https://arxiv.org/abs/1704.05796); [Radford et al., 2017](https://arxiv.org/abs/1704.01444); [Olah et al., 2017](https://distill.pub/2017/feature-visualization/); [Goh et al., 2021](https://distill.pub/2021/multimodal-neurons/)). However, observations of **polysemanticity** ([Nguyen et al., 2016](https://arxiv.org/abs/1602.03616); [Olah et al., 2020](https://distill.pub/2020/circuits/zoom-in/)) and the **Superposition Hypothesis** ([Elhage et al., 2022, Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)) shifted mechanistic interpretability toward dictionary learning via **Sparse Autoencoders (SAEs)** ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features); [Cunningham et al., 2023](https://arxiv.org/abs/2309.08600); [Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/); [Gao et al., 2024](https://arxiv.org/abs/2406.04093); [Bussmann et al., 2024, BatchTopK SAEs, arXiv:2412.06410](https://arxiv.org/abs/2412.06410)). Meanwhile, cautionary studies emphasized that random linear directions can also appear deceptively selective on natural inputs ([Szegedy et al., 2014](https://arxiv.org/abs/1312.6199); [Elhage et al., 2023, Privileged Bases](https://transformer-circuits.pub/2023/privileged-basis/index.html); [Hewitt & Liang, 2019](https://arxiv.org/abs/1909.03368); [Makelov et al., 2023](https://arxiv.org/abs/2311.17030); [Zimmermann et al., 2023](https://arxiv.org/abs/2307.05471); [Korznikov et al., 2026, arXiv:2602.14111](https://arxiv.org/abs/2602.14111)), establishing rigorous random-direction controls as non-negotiable for any neuron-basis claim.

### 3.2 Goodfire's Reassessment: "Neural Networks Are Already Clean" & "Neurons as an Interpretable Basis"
Two closely linked 2026 Goodfire publications fundamentally challenged the view that native MLP neurons are hopelessly entangled:

1. **Cammarata (Oct 2026), *"Neural Networks Are Already Clean"*** ([already-clean.goodfire.com](https://already-clean.goodfire.com/)):
   - Argues canonical polysemanticity in InceptionV1 was largely a microscope/architecture artifact rather than arbitrary superposition, proposing **recursive generalization** (structured semantic branching) as the dominant motif.
   - Distinguishes **dials** (early layers where intermediate magnitudes matter continuously) from **detectors** (later layers where tail activations carry nearly all causal weight), and warns that raw activation scales matter more than flattened percentiles.
   - Reports two critical quantitative tests on vision/language networks: (i) **Rotational recovery**—optimizing an orthogonal rotation of a layer to maximize activation concentration lands back on native neurons; and (ii) **SAE near-copy audit**—in late layers, ~88% of SAE activity corresponds to near-copies of single native neurons, and ablating SAE directions that match no native neuron leaves accuracy essentially unchanged. Also notes a **scale effect**: SAEs help most in small models with coarse neurons, whereas larger models develop cleaner native neurons.

2. **Tigges, Kowal, McGrath, Lewis, and Cammarata (Nov 2026), *"Neurons as an Interpretable Basis"*** ([goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)):
   - Studies MLP/MoE neurons in `Qwen3.6-35B-A3B` across three rigorous empirical pillars:
     1. **Functional Sparsity**: Mean-ablating central percentile bands (`[p10, p90]`, `[p3, p97]`) or retaining only Top-$K$ activations per forward pass (ablating up to 92.2% of routed neuron activations) causes only minor degradation (1.2–2.2 points on non-reasoning benchmarks; $\Delta\text{loss} = +0.054$), whereas complement ablation and random-$K$ controls catastrophically destroy performance ($\Delta\text{loss} > +2.3$). A tiny recovery fine-tune (<0.001% compute) restores full reasoning performance. Further sparsity is corroborated via RelP ([Jafari et al., 2025, arXiv:2508.21258](https://arxiv.org/abs/2508.21258)) and neuron-localized transcoders ([Shabalin & Piotrowski, 2026, arXiv:2610.24521](https://arxiv.org/abs/2610.24521)).
     2. **Computational Subcircuits & Modes**: Rather than judging semantic monosemanticity subjectively, they decompose each firing via **first-order Taylor attribution through linearized RMSNorm** into upstream drivers/suppressors ($\delta, \omega$, net of layer mean $\mu_j$), TF-IDF normalize these profiles, and cluster firings into **subcircuits and modes**, cross-checked against downstream reader attributions $r_k(f)$. Most neurons have a single mode or a single causally dominant mode.
     3. **Random-Direction Baselines & Causal Evaluation**: Relative to random directions, native neurons (a) recover function far more sparsely (8 neurons match 128–256 random directions), (b) wire selectively to specific downstream readers, and (c) **narrow in meaning as activation strength increases** whereas random directions remain heterogeneous. Neuron descriptions achieve ~95% detection accuracy and recover ~73% of single-neuron ablation damage in token-level simulation.

---

## 4. Mechanistic Interpretability of Physics Models and Neural PDEs

Between late 2025 and late 2026, mechanistic interpretability expanded rapidly into scientific machine learning—yet **almost exclusively via SAEs and probes rather than native neurons**:

- **B. Tolooshams, A. Shen, and A. Anandkumar (2025), *"Mechanistic Interpretability with Sparse Autoencoder Neural Operators"* ([arXiv:2509.03738](https://arxiv.org/abs/2509.03738))**: Introduces function-space SAEs instantiated with Fourier Neural Operators (SAE-FNOs) enforcing both concept and spatial-domain sparsity across mesh discretizations.
- **K. Rosenfeld and M. Sonnewald (2026), *"Sparse Probes and Murky Physics: A Case Study of Interpretability Challenges in a Foundation Model for Continuum Dynamics"* ([arXiv:2606.11657](https://arxiv.org/abs/2606.11657))**: Audits a continuum-dynamics foundation model (*Walrus* by Polymathic AI) using a Sparse Autoencoder trained on internal representations and evaluated against fluid invariants such as enstrophy, documenting genuine interpretability challenges including intermittent feature recruitment and discrepancies between emulator internals and analytical solvers. (For $L_1$-regularized sparse linear probing methodology, see [Gurnee et al., 2023, arXiv:2305.01610](https://arxiv.org/abs/2305.01610) and [Hewitt & Liang, 2019, arXiv:1909.03368](https://arxiv.org/abs/1909.03368).) This provides a crucial skeptical counterpoint: physics foundation models may NOT automatically look as clean as discrete-token LLMs!
- **Z. Qi and C. Earls (2026), *"Mechanistic Interpretability and Causal Feature Steering of Neural Quantum States via Sparse Autoencoders"* ([arXiv:2607.01336](https://arxiv.org/abs/2607.01336))**: Uses SAEs on neural quantum states to extract physical order parameters (e.g., staggered magnetization) and demonstrates smooth causal feature steering of physical observables.
- **N. N. Patil, Eshwar R. A., and G. V. Honnavar (2026), *"PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders"* ([arXiv:2609.07061](https://arxiv.org/abs/2609.07061))**: Applies overcomplete SAEs to PINN hidden activations, discovering unsupervised features corresponding to Burgers shocks and Allen–Cahn phase interfaces, validated via hidden-state interventions.

---

## 5. Identified Research Gap and Novelty of This Study

| Dimension | Goodfire (2026) | Physics Mech-Interp (2025–2026) | **This Study (GPhyT Native Neurons)** |
| :--- | :--- | :--- | :--- |
| **Domain** | Text LLMs (Qwen3/3.6) & ImageNet Vision | PINNs, FNOs, Walrus, NQS | **GPhyT Multi-Physics Foundation Model** (`arXiv:2509.13805`) |
| **MLP Architecture** | Gated SwiGLU (`SiLU(g) * u`) / ConvNeXt | MLP PINNs / FNO / Axial Transformers | **Dense GELU MLP** (`Linear -> GELU -> Linear`) + Linear Detokenizer |
| **Primary Unit Studied** | Native MLP neurons vs. Random & SAEs | SAEs & Sparse Probes (native basis largely untested) | **Native MLP neurons directly compared vs. Random Orthogonal, PCA, and BatchTopK SAEs** |
| **Interpretability Ground Truth** | Natural language descriptions + LLM judges | Physical observables (enstrophy, shocks, order params) | **Exact PDE/fluid observables + Direct Field Lens ($16\times16\times5$) + Causal Simulation Recovery** |
| **Causal Steering Verification** | Context-gated steering / ablation | SAE latent steering (PINN / NQS) | **Single-neuron global & spatially-localized steering + counterfactual patching + $M=30$ norm-matched controls + zero-shot OOD rollouts** |
| **Scale Sweep** | Small vs. Medium vs. Large Vision / 35B LLM | Single scale | **All 4 official GPhyT scales (`S`, `M`, `L`, `XL`), with largest fitting scale as main model** |

---

## 6. Methodological Best Practices Adopted

Following [Lones (2021, arXiv:2108.02497)](https://arxiv.org/abs/2108.02497), [Lipton & Steinhardt (2018, arXiv:1807.03341)](https://arxiv.org/abs/1807.03341), [Nanda's Research Process](https://www.lesswrong.com/s/5GT3yoYM9gRmMEKqL), [Schulman (2017)](http://joschu.net/blog/opinionated-guide-ml-research.html), and the [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist):
- **Zero Trajectory Leakage**: All discovery statistics (percentiles, mean-ablation baselines, subcircuit clustering, rule fitting, SAE training, gradient candidate screening) are computed strictly on a **trajectory-disjoint discovery split**; all reported claims are evaluated on **held-out test trajectories** and **zero-shot OOD datasets**.
- **Trajectory-Level Statistical Inference**: Spatiotemporal tokens within a simulation trajectory are strongly autocorrelated; all confidence intervals (10,000 paired bootstrap resamples) and hypothesis tests (paired Wilcoxon signed-rank on trajectory-matched sparsity runs, unpaired Mann–Whitney U on independent unit sets, exact Monte Carlo permutation tests following [Phipson & Smyth, 2010](https://doi.org/10.2202/1544-6115.1585) with Shapiro–Wilk normality diagnostics, and family-wise error control via [Holm, 1979](https://www.jstor.org/stable/4615733)) are clustered at the **independent trajectory level**, never treating tokens as i.i.d. Haar-random orthogonal basis controls follow [Mezzadri (2007, arXiv:math-ph/0609050)](https://arxiv.org/abs/math-ph/0609050), mode clustering uses Leiden ([Traag, Waltman & van Eck, 2019, arXiv:1810.08473](https://arxiv.org/abs/1810.08473)), and vortex-vs-strain $Q$-criterion observables follow [Hunt, Wray & Moin (1988)](https://ntrs.nasa.gov/citations/19890015184).
- **Explicit Skeptical Controls**: Every native-neuron claim is benchmarked against complement ablation, random-$K$ neurons, random orthogonal rotations $Q \in O(d_{\text{mlp}})$, PCA directions, norm-matched random steering controls, and trained BatchTopK SAEs. Negative results (e.g., if early layers behave as non-sparse continuous dials, or if certain observables are distributed rather than neuron-localized) will be reported prominently alongside positive results.
