# Preregistration: Native Neuron Interpretability and Causal Steering on the General Physics Transformer (GPhyT)

**Preregistration Date:** 2026-12-04 (Committed and pushed to GitHub BEFORE any pretrained model inference, activation harvesting, training, or experimental result exists.)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Target Models:** Official pretrained `flwi/Physics-Foundation-Model` checkpoints (`gphyt-XL`, `gphyt-L`, `gphyt-M`, `gphyt-S`) from [Wiesner et al. (2025, arXiv:2509.13805)](https://arxiv.org/abs/2509.13805).  
**Theoretical Framework:** Direct adaptation and falsifiable test of Goodfire's *"Neural Networks Are Already Clean"* ([Cammarata, 2026](https://already-clean.goodfire.com/)) and *"Neurons as an Interpretable Basis"* ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)).

> **Audit note (added 2026-12-06; the preregistered text below is otherwise unchanged):** see [`preregistration-addendum-2026-12-06.md`](preregistration-addendum-2026-12-06.md) for the literal evaluation rules applied by the independent audit and the confirmatory H6 replication on fresh trajectories.

---

## 1. Pre-Specified Main Model Selection Rule (Hardware Constraint)

Because Goodfire's research predicts that native neuron cleanliness improves with model scale, we pre-specify the following deterministic rule to select our **Main Model** on the available local hardware (**NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB VRAM**):

1. In **Run 0**, benchmark peak VRAM and runtime of `gphyt-XL` (`bfloat16`, batch size 1–2) across (a) forward pass with MLP activation caching, (b) 25-step autoregressive rollout, and (c) layer-chunked / gradient-checkpointed backward pass for single-step physical observable attribution.
2. **Decision Rule**:
   - If `gphyt-XL` (`bfloat16`, 32 layers, 5,120 MLP neurons/layer = 163,840 neurons) completes all three operations under 7.2 GB peak VRAM without OOM, **`gphyt-XL` is locked as the Main Model**.
   - Otherwise, test `gphyt-L` (`bfloat16`, 24 layers, 4,096 MLP neurons/layer = 98,304 neurons); if it passes under 7.2 GB, **`gphyt-L` is locked as the Main Model**.
   - Otherwise, **`gphyt-M`** (`fp32`/`bf16`, 12 layers, 36,864 neurons) is locked as the Main Model.
3. Regardless of which scale is locked as Main Model, **all four scales (`S`, `M`, `L`, and `XL` if forward-feasible)** are evaluated in the cross-scale comparison to test Goodfire's scale-cleanliness hypothesis.

---

## 2. Datasets and Strict Zero-Leakage Splitting Protocol

### 2.1 Curated Multi-Physics Evaluation Corpus
Four real PDE test datasets from [The Well](https://huggingface.co/polymathic-ai) covering both in-distribution training regimes and zero-shot out-of-distribution (OOD) generalization regimes from Table 2 of [arXiv:2509.13805](https://arxiv.org/abs/2509.13805):
1. **In-Distribution (Thermal Convection):** `polymathic-ai/rayleigh_benard` (2 test HDF5 files covering distinct Prandtl numbers, active fields `[pressure, density/buoyancy, vel_x, vel_y]`).
2. **In-Distribution (Incompressible Shear):** `polymathic-ai/shear_flow` (2 test HDF5 files covering distinct Schmidt numbers, active fields `[pressure, vel_x, vel_y]`).
3. **Zero-Shot OOD Boundary Condition (Compressible Shocks):** `polymathic-ai/euler_multi_quadrants_openBC` (`chunk_40`, active fields `[pressure, density, vel_x, vel_y]`).
4. **Zero-Shot OOD Physics (Turbulent Cooling Mixing Layer):** `polymathic-ai/turbulent_radiative_layer_2D` (4 test HDF5 files across cooling times $t_{\text{cool}}$, active fields `[pressure, density, vel_x, vel_y]`).

Plus a **Controlled Synthetic Analytical PDE Diagnostic Suite** (used strictly for mechanistic probing & counterfactual validation, never mixed into The Well benchmark aggregates): Lamb–Oseen / Taylor–Green vortex, 2D planar Riemann shock, Kelvin–Helmholtz shear layer, buoyant thermal plume, and controlled $\Delta t \in \{1, 2, 4, 8\}$ time-stride series.

### 2.2 Strict Trajectory-Disjoint Splits (Anti-Leakage Guarantee)
Within every HDF5 dataset, **independent simulation trajectories** (not frames or time windows!) are deterministically partitioned (`seed=42`) into:
- **Discovery Split (50% of trajectories)**: Used exclusively to compute per-neuron activation means $\bar{a}_{L,n}$, standard deviations $\sigma_{L,n}$, quantile thresholds (`p1..p99.9`), PCA bases, rotational optimization matrices $R$, subcircuit TF-IDF centroids & Leiden modes, interpretable physical-observable rules, BatchTopK SAE weights, and gradient-attribution steering candidate rankings.
- **Validation Split (20% of trajectories)**: Used exclusively for SAE hyperparameter selection, rule model selection, and steering candidate shortlisting.
- **Held-Out Test Split (30% of trajectories)**: **Touched ONLY for final evaluation of all pre-specified hypotheses.** Zero time steps from any held-out test trajectory appear in Discovery or Validation. Verified automatically by `tests/test_data_splits.py`.

---

## 3. Pre-Specified Hypotheses, Primary Metrics, and Falsification Criteria

### H1 — Functional Sparsity of Dense-GELU Physics MLP Neurons
- **Statement**: Retaining only the top $K \le 20\%$ (and testing $K \in \{1\%, 2\%, 5\%, 8\%, 10\%, 20\%, 50\%\}$) of native MLP activations by $|a|$ per token/layer (mean-ablating the remainder using Discovery means $\bar{a}_{L,n}$) preserves 1-step normalized MSE (NMSE) within $\le 1.5\times$ intact baseline on the Main Model across held-out trajectories and maintains bounded 10-step rollout error, significantly outperforming (i) complement ablation (ablating top-$K$) and (ii) random-$K$ neuron retention.
- **Primary Metric**: Held-out 1-step NMSE ratio $\text{NMSE}_{\text{sparse}} / \text{NMSE}_{\text{intact}}$ (computed only over each dataset's active physical channels `DATASET_FIELDS`, matching `gphyt/train/model_eval.py`) and 10-step rollout NMSE.
- **Statistical Test**: Trajectory-paired Wilcoxon signed-rank test (native Top-$K$ vs. Random-$K$ and Complement-$K$) with Holm–Bonferroni correction across $K$ levels; 10,000-resample trajectory-level paired bootstrap 95% CIs.
- **Falsification Criterion**: H1 is **falsified** if at $K = 20\%$, native Top-$K$ yields held-out 1-step NMSE $> 2.0\times$ intact baseline OR does not significantly outperform Random-$20\%$ ($p_{\text{adj}} \ge 0.01$).

### H2 — Privileged Native Basis Over Random Orthogonal and PCA Bases
- **Statement**: The native MLP neuron coordinates are causally privileged over arbitrary directions in MLP hidden space:
  - **H2a (Causal Sparsification Privilege)**: At matched sparsity $K \in \{5\%, 10\%, 20\%\}$, native Top-$K$ sparsification yields strictly lower held-out 1-step NMSE than identical Top-$K$ sparsification applied in 3 Haar-random orthogonal bases $Q \in O(d_{\text{mlp}})$ and in the Discovery PCA basis $U_{\text{PCA}}$.
  - **H2b (Rotational Recovery)**: Optimizing an orthogonal rotation $R \in SO(d_{\text{mlp}})$ from a random orthogonal start to maximize Discovery activation kurtosis ($L_4 / L_2^2$) converges to higher Hungarian-matched maximum axis cosine similarity with the standard basis than random orthogonal matrices ($p < 0.001$).
- **Primary Metrics**: (H2a) Paired NMSE advantage $\Delta \text{NMSE} = \text{NMSE}_{Q\text{-Top}K} - \text{NMSE}_{\text{native-Top}K}$ across trajectories; (H2b) Mean Hungarian-matched $|\cos(R_{:,i}, e_{\pi(i)})|$ vs. random orthogonal null distribution.
- **Falsification Criterion**: H2 is **falsified** if native Top-$K$ fails to outperform random orthogonal Top-$K$ at $K \in \{10\%, 20\%\}$ ($p_{\text{adj}} \ge 0.01$ or effect size $r < 0.3$), OR if rotational kurtosis recovery fails to exceed the random orthogonal null.

### H3 — Physical Selectivity, Few Computational Modes, Tail Narrowing, and Scaling Cleanliness
- **Statement**: Relative to matched random orthogonal directions in the same layer, native MLP neurons exhibit:
  - **H3a**: Higher peak physical-observable selectivity (max Spearman $|\rho|$ across the 25-observable suite) and higher tail physical purity at $>p_{95}$ / $>p_{99}$.
  - **H3b**: Fewer computational modes (via linearized-LayerNorm Taylor input attribution + Leiden community detection), stronger **narrowing** of dominant mode / physical regime fraction as activation rises from $p_{90}$ to $p_{99.9}$, and higher concentration (Gini / inverse participation ratio) of downstream reader attributions.
  - **H3c (Scale Trend)**: Functional sparsity tolerance (NMSE ratio at Top-10%) and mean neuron physical selectivity improve monotonically or positively with model scale from `gphyt-S` $\to$ `gphyt-M` $\to$ `gphyt-L` $\to$ `gphyt-XL`.
- **Falsification Criterion**: H3a/H3b are **falsified** if native neurons do not exceed random orthogonal directions ($p_{\text{adj}} \ge 0.01$ across stratified neurons); H3c is **falsified** if Spearman correlation between $\log(\text{params})$ and cleanliness metrics is $\le 0$.

### H4 — Native Neurons vs. BatchTopK Sparse Autoencoders (SAEs)
- **Statement**: On representative early, middle, and late MLP layers, BatchTopK SAEs ($4\times$ overcomplete, 3 seeds) exhibit substantial alignment with native neurons (measurable fraction of active SAE atoms with $\max_n |\cos(d_i, e_n)| > 0.8$), and ablating non-neuron-aligned SAE directions ($\max_n |\cos| < 0.7$) produces modest MSE impact relative to ablating neuron-aligned SAE directions. We test head-to-head whether native neurons match or outperform SAE atoms on (i) physical selectivity, (ii) ablation-damage recovery, and (iii) single-unit causal steering specificity.
- **Falsification Criterion**: The "native neurons suffice" claim is **falsified** (a valuable positive result for SAEs!) if $< 10\%$ of SAE atoms align with native neurons AND ablating non-aligned SAE atoms degrades physics NMSE more than ablating aligned atoms AND SAE latents achieve significantly higher causal steering specificity than native neurons ($p_{\text{adj}} < 0.01$).

### H5 — Held-Out Predictability and Causal Ablation-Damage Recovery
- **Statement**: Compact interpretable physics-observable rules fitted solely on Discovery trajectories achieve held-out test Detection AUROC $> 0.80$ (distinguishing firing $>p_{95}$ from matched same-dataset non-firing $<p_{50}$ patches) and positive Causal Ablation-Damage Recovery Score $> 0.30$ (replacing real neuron activations with rule-predicted activations recovers $>30\%$ of single-neuron mean-ablation MSE damage), significantly exceeding matched rules fitted to random orthogonal directions.
- **Falsification Criterion**: H5 is **falsified** if median held-out Detection AUROC $\le 0.70$ or median Causal Ablation-Damage Recovery Score $\le 0.15$ or does not exceed random-direction rules ($p_{\text{adj}} \ge 0.01$).

### H6 — Existence and Causal Specificity of Steerable Native Physics Neurons (Primary User Deliverable)
- **Statement**: There exists **at least one** (target $\ge 3$ across distinct physical mechanisms such as effective $\Delta t$ evolution rate, vorticity/curl, compressibility/shock sharpness, buoyancy/plume transport, bulk velocity/momentum, or spectral sharpening) native MLP neuron $(L, n)$ in the Main Model satisfying **ALL FIVE** pre-specified causal criteria on **held-out test trajectories**:
  1. **Monotonic Dose-Response**: Across steering strengths $\alpha \in \{-3, -2, -1, 0, +1, +2, +3\}\sigma_{L,n}$ (additive or clamping), the target physical observable shift $\Delta \Phi(\hat{X})$ is strongly monotonic (Spearman $|\rho| \ge 0.85, p < 0.01$).
  2. **Significance Over Norm-Matched Controls**: At operating strength $\alpha = \pm 2\sigma$ (or $\pm 3\sigma$), $|\Delta \Phi|$ exceeds $M = 30$ **norm-matched random neurons** AND $M = 30$ **norm-matched random directions** in layer $L$ (Holm–Bonferroni adjusted permutation/Wilcoxon $p_{\text{adj}} < 0.001$, standardized effect size Cohen's $d > 1.5$).
  3. **Physical Specificity & Rollout Stability**: The target-to-collateral shift ratio exceeds the 95th percentile of norm-matched random controls, and 10-step autoregressive rollouts remain finite and physically coherent (no NaN/Inf explosion, bounded global divergence/energy drift).
  4. **Spatial Locality**: Steering neuron $(L, n)$ inside a restricted spatial patch mask ($2\times 2$ patches) concentrates the 1-step physical delta inside the masked region ($> 60\%$ of delta energy within masked region + 1-patch halo) and propagates coherently into adjacent patches over subsequent rollout steps.
  5. **Necessity & Counterfactual Transfer**: Mean-ablating neuron $(L, n)$ on trajectories where it naturally fires strongly shifts $\Phi$ in the predicted opposite direction, OR counterfactual activation patching (transplanting $a_{L,n}$ from a high-$\Phi$ donor prompt into a low-$\Phi$ recipient prompt) causally shifts $\Phi$ significantly above patched random-neuron controls ($p_{\text{adj}} < 0.01$).
- **Bonus Generalization Test (Pre-Specified)**: Test whether discovered steerable neurons generalize **zero-shot** to OOD physics (`euler_multi_quadrants_openBC`, `turbulent_radiative_layer_2D`) and synthetic analytical PDE stimuli.
- **Falsification Criterion**: H6 is **falsified** if zero screened neurons across all layers of the Main Model pass criteria (1)–(5) on held-out test trajectories.

---

## 4. Pre-Specified vs. Post-Hoc Analysis Tracking

- Every test listed in Section 3 is **pre-specified (confirmatory)** and will be reported verbatim in the paper regardless of whether the outcome is positive, mixed, or negative.
- Any additional follow-up experiment motivated by inspecting empirical results (e.g., investigating an unexpected boundary-artifact neuron, multi-neuron circuit motif, or layer-specific failure mode) will be explicitly labeled **[Exploratory / Post-Hoc]** in all reports and in the paper.
- No candidate neuron selected via Discovery/Validation will ever be cherry-picked on the Held-Out Test Split: shortlists of candidate steerable neurons are frozen on Validation before touching Held-Out Test!
