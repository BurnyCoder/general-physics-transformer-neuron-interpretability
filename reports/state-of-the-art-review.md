# State-of-the-Art Methods Review: Native Neuron Interpretability, Baselines, and Causal Steering

**Date:** 2026-12-04  
**Project:** Native Neuron Interpretability and Causal Steering on the General Physics Transformer (GPhyT)

---

## 1. Purpose

This document catalogs the state-of-the-art (SoTA) mechanistic interpretability methods applicable to GPhyT (`arXiv:2509.13805`), maps each method to its original paper and mathematical formulation, and explicitly documents **which components we adopt verbatim** versus **where GPhyT's architecture (`LayerNorm + GELU + LinearDetokenizer + Forward Euler`) requires mathematically faithful adaptation**.

---

## 2. Method Comparison Matrix

| Method Family | Representative Source | Core Mathematical Mechanism | Strengths | Known Pitfalls / Limitations | Our Usage Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Activation-Strength Sparsification (Top-$K$ & Percentile Bands)** | [Tigges et al. (2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) | Retain top-$K$ units by $|a_i|$ per token or outside $[p_q, p_{1-q}]$; replace masked activations with per-neuron dataset mean $\bar{a}_i$. | Directly tests functional sparsity of the native basis without training auxiliary models. | Mean-ablation preserves constant bias while zero-ablation shifts mean; early "dial" layers may tolerate less sparsity than late "detector" layers. | **Primary Pillar 1 Method** (with zero-ablation ablation check). |
| **Random Orthogonal Basis & PCA Sparsification Control** | [Elhage et al. (2023)](https://transformer-circuits.pub/2023/privileged-basis/index.html); [Tigges et al. (2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) | Rotate centered activations $u = Q^\top (a - \bar{a})$ via Haar-random $Q \in O(d_{\text{mlp}})$ (or PCA basis $U_{\text{PCA}}$), apply identical Top-$K$ masking in $u$-space, invert $a' = \bar{a} + Q u_{\text{topk}}$. | Exact norm- and dimension-preserving null test for whether the native coordinate axes are causally privileged. | Requires careful centering by $\bar{a}$ so random rotations do not suffer an unfair mean-shift penalty relative to per-neuron mean ablation. | **Mandatory Pillar 1 Control** (3 random $Q$ seeds + PCA). |
| **Rotational Sparsity / Kurtosis Recovery** | [Cammarata (2026)](https://already-clean.goodfire.com/) | Optimize $R \in SO(d_{\text{mlp}})$ via Cayley map $R = (I - A)(I + A)^{-1}$ from random init to maximize activation kurtosis / Top-$K$ energy concentration of $R^\top a$. | Tests whether the native neuron basis is a unique sparse optimum in rotation space. | Full $5120 \times 5120$ matrix inversion per step is heavy on 8 GB VRAM; tractable via block/subspace or bf16/float32 layer-wise optimization (or smaller subspace projection with exact orthogonality). | **Pillar 1 Privileged-Basis Verification**. |
| **First-Order Linearized-Norm Taylor Subcircuit Attribution + Leiden Modes** | [Tigges et al. (2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis); [Binder et al. (2016)](https://arxiv.org/abs/1604.00825) | Linearize pre-MLP normalization at each token's actual scale to decompose $z_{L,n} = \sum_j c_{j \to n}$ exactly across upstream writes; subtract layer-mean $\mu_j$; split drivers/suppressors; TF-IDF + $L_2$ normalize; k-NN cosine graph + Leiden clustering. | Objective, computation-first mode counting that avoids subjective semantic grouping; exact sum check. | Goodfire formulated this for `RMSNorm + SwiGLU` (2 lanes: gate & up). GPhyT uses `LayerNorm + GELU` (1 pre-activation lane + mean-centering Jacobian $P$). | **Primary Pillar 2 Method** (mathematically adapted to `LayerNorm + GELU`). |
| **Direct Field Lens (Detokenizer Projection)** | Analogous to Logit Lens ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)) | Project neuron write column $W_{\text{down}}[:, n] \in \mathbb{R}^d$ directly through GPhyT's linear `Detokenizer` to obtain its $16 \times 16 \times 5$ physical derivative kernel. | Exact linear readout of what spatial/channel derivative pattern a neuron directly writes to $\partial \hat{X}/\partial t$ (especially faithful in late layers). | Ignores intermediate nonlinearities for early layers; must be corroborated with actual causal steering & downstream reader attributions. | **GPhyT-Specific Native Analysis Tool**. |
| **BatchTopK Sparse Autoencoders (SAEs)** | [Bussmann et al. (2024, arXiv:2412.06410)](https://arxiv.org/abs/2412.06410); [Gao et al. (2024)](https://arxiv.org/abs/2406.04093); [Patil et al. (2026)](https://arxiv.org/abs/2609.07061) | Overcomplete dictionary $D \in \mathbb{R}^{d_{\text{mlp}} \times M}$ ($M = 4d_{\text{mlp}}$) keeping top $B \cdot k$ activations across each batch, minimizing MSE reconstruction loss with auxiliary dead-latent loss. | Strongest SoTA unsupervised dictionary-learning baseline; directly tests Goodfire's near-copy & unique-direction ablation claims. | Sensitive to seed, $k$, and expansion factor; reconstruction error can introduce confounding drift if evaluated naively. | **Primary Learned Baseline** (multi-seed, multi-$k$, early/mid/late layers). |
| **Sparse Linear Probes** | [Rosenfeld & Sonnewald (2026, arXiv:2606.11657)](https://arxiv.org/abs/2606.11657); [Hewitt & Liang (2019)](https://arxiv.org/abs/1909.03368) | $L_1$-regularized (Lasso) linear regression from residual stream or MLP layer activations onto physical observables (vorticity, enstrophy, divergence, $\Delta t$). | Direct comparison with Walrus continuum-dynamics interpretability benchmark; checks whether physical quantities are linearly encoded even if distributed. | High probe $R^2$ proves decodability, NOT causal usage or single-neuron localization. | **Representation Baseline** (contextualizes distributed vs. localized encoding). |
| **Gradient-Attribution Screening + Causal Single-Neuron Steering & Patching** | [Vig et al. (2020)](https://arxiv.org/abs/2004.12265); [Meng et al. (2022)](https://arxiv.org/abs/2202.05262); [Templeton et al. (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/); [Qi & Earls (2026)](https://arxiv.org/abs/2607.01336) | Screen all neurons via $a_{L,n} \cdot \partial \Phi(\hat{X})/\partial a_{L,n}$ and $|\partial \Phi / \partial a_{L,n}|\sigma_{L,n}$; validate top candidates with additive/clamping dose-response sweeps, spatially-localized patch steering, counterfactual activation patching, and norm-matched random controls. | Scales across 163,840 neurons (`gphyt-XL`) in minutes while providing strict interventional causality (both sufficiency and necessity). | First-order gradients can miss saturating/non-monotonic effects; large $\alpha$ steering can push activations OOD and destabilize rollouts. | **Primary Pillar 3 Method** (directly fulfills user steering goal). |

---

## 3. Exact Mathematical Adaptations for GPhyT

### 3.1 Adapting Goodfire's Linearized-Norm Taylor Decomposition from `RMSNorm + SwiGLU` to `LayerNorm + GELU`
In `gphyt/models/transformer/attention.py`, layer $L$'s MLP computes:
$$h_t^{\text{pre}} = h_t^{\text{att}}, \qquad \tilde{h}_t = \text{LayerNorm}_2(h_t^{\text{pre}}) = \gamma_L \odot \frac{h_t^{\text{pre}} - \mu(h_t^{\text{pre}})\mathbf{1}}{\sqrt{\text{Var}(h_t^{\text{pre}}) + \epsilon}} + \beta_L$$
$$z_{L,n}(t) = w_{\text{up}, n}^\top \tilde{h}_t + b_{\text{up}, n}, \qquad a_{L,n}(t) = \text{GELU}(z_{L,n}(t))$$
Because the residual stream $h_t^{\text{pre}} = d_{\text{tok}}(t) + \sum_{\ell=0}^{L} d_{\text{att},\ell}(t) + \sum_{\ell=0}^{L-1} \sum_{j=1}^{d_{\text{mlp}}} d_{\text{mlp},\ell,j}(t)$ is an **exact additive sum** of upstream component writes, freezing the LayerNorm scale $s_t = \sqrt{\text{Var}(h_t^{\text{pre}}) + \epsilon}$ gives the **exact** linear functional:
$$v_{L,n}(t) = \frac{1}{s_t}\left(I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top\right)\left(\gamma_L \odot w_{\text{up}, n}\right)$$
such that:
$$z_{L,n}(t) = \underbrace{\left(w_{\text{up}, n}^\top \beta_L + b_{\text{up}, n}\right)}_{\text{effective bias } \tilde{b}_{L,n}} + \sum_{u \in \mathcal{U}(<L)} \underbrace{v_{L,n}(t)^\top d_u(t)}_{c_{u \to (L,n)}(t)}$$
This identity holds to floating-point precision (`< 1e-5` in fp32), which we explicitly verify via a dedicated unit test (`tests/test_subcircuits.py`). Similarly, the neuron's downstream write $w_{L,n}(t) = a_{L,n}(t) W_{\text{down}}^{(L)}[:, n]$ induces exact first-order effects on downstream neurons $k$ in layers $L' > L$ via $r_k(t) = \text{GELU}'(z_{L',k}(t)) \, v_{L',k}(t)^\top w_{L,n}(t)$, and direct physical-field effects via $\text{Detokenizer}(w_{L,n}(t))$.

### 3.2 Handling GELU Asymmetry (Positive Tail vs. Negative Dip)
Goodfire's SwiGLU neurons have symmetric unbounded positive and negative poles (`gate * up`). In GPhyT's GELU MLP, $a = \text{GELU}(z) \in [-0.1700, +\infty)$:
- Large positive activations ($z > 0$, tail $> p_{95}, p_{99}$) carry unbounded linear signal.
- Moderate negative pre-activations ($z \in [-2, 0]$, peaking at $z \approx -0.75, a \approx -0.17$) produce a bounded negative activation regime, while strongly negative $z \ll -3$ suppresses the neuron to $a \approx 0$.
Therefore, we explicitly track **both** post-GELU activation $a$ (primary, matching causal residual-stream contribution $a \cdot W_{\text{down}}[:, n]$) and pre-GELU $z$, and include an explicit ablation separating the positive tail ($a > 0$) from the negative GELU trough ($a < 0$).

### 3.3 Exact Norm-Matched Steering Controls
A classic pitfall in neuron steering is comparing an unnormalized intervention against a weaker random baseline. When steering neuron $(L, n)$ by adding $\Delta a_n = \alpha \sigma_n$, the perturbation injected into the residual stream at steered tokens is $\Delta h = \Delta a_n \, W_{\text{down}}^{(L)}[:, n]$ with Euclidean norm $\|\Delta h\|_2 = |\alpha| \sigma_n \|W_{\text{down}}^{(L)}[:, n]\|_2$. For every random-neuron control $m \neq n$ and every random unit direction $r \in \mathbb{R}^{d_{\text{mlp}}}$ in layer $L$, we scale the control perturbation so that **$\|\Delta h_{\text{ctrl}}\|_2 = \|\Delta h_{\text{target}}\|_2$ identically** (matching residual-stream intervention energy to machine precision!).

---

## 4. Reuse vs. Custom Implementation Decisions

- **Reused directly from official source**:
  - `PhysicsTransformer`, `AttentionBlock`, `MLP`, `Tokenizer`, `Detokenizer`, `FiniteDifference`, and `model_specs` vendored verbatim from [FloWsnr/General-Physics-Transformer](https://github.com/FloWsnr/General-Physics-Transformer) (`third_party/General-Physics-Transformer/`).
  - Pretrained weights `gphyt-S.pth`, `gphyt-M.pth`, `gphyt-L.pth`, `gphyt-XL.pth` from [flwi/Physics-Foundation-Model](https://huggingface.co/flwi/Physics-Foundation-Model).
  - Real multi-physics PDE datasets & `stats.yaml` from [The Well (`polymathic-ai`)](https://huggingface.co/polymathic-ai).
  - Standard libraries: `igraph` + `leidenalg` for Leiden community detection, `scipy.optimize.linear_sum_assignment` for Hungarian basis alignment, `scikit-learn` for Lasso probes and AUROC, `torch` hooks for interventions.
- **Custom modular code (`src/gphyt_interp/`)**:
  - Hook & intervention engine, physics observables library, linearized-LayerNorm Taylor attribution, Direct Field Lens, Cayley rotational-sparsity test, BatchTopK SAE trainer with live dashboard, causal steering & counterfactual patching suite, trajectory-clustered statistical testing, and zero-hand-typed artifact generation.
