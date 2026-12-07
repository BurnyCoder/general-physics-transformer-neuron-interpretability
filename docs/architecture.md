# Architecture & Data Flow Documentation

## 1. Target Model Architecture: General Physics Transformer (GPhyT)

Vendored verbatim from [FloWsnr/General-Physics-Transformer](https://github.com/FloWsnr/General-Physics-Transformer) ([Wiesner, Gray, Wessling & Baek, 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805)):

```mermaid
flowchart LR
    IN["Input Physics Prompt<br/>X: (B, 4, 256, 128, 5)<br/>[p, rho, T, u_x, u_y]"] --> FD["FiniteDifference (2nd-order)<br/>Concat [X, dt, dh, dw]<br/>(B, 4, 256, 128, 20)"]
    FD --> TOK["LinearTokenizer<br/>Patch (1, 16, 16)<br/>512 Tokens: (B, 4, 16, 8, d)"]
    TOK --> POS["AbsPositionalEmbedding"]
    POS --> BLK["N x AttentionBlock<br/>(S:12, M:12, L:24, XL:32)"]
    subgraph Block["Inside AttentionBlock[L] (Hook Target)"]
        LN1["LayerNorm1"] --> ATT["SpatioTemporalAttention<br/>(Full 512x512)"]
        ATT --> RES1["+ Residual h_att"]
        RES1 --> LN2["LayerNorm2<br/>(Linearized for Taylor Attribution)"]
        LN2 --> UP["MLP Linear Up<br/>d -> 4d (z)"]
        UP --> GELU["GELU Activation (a)<br/>PRIMARY HOOK SITE"]
        GELU --> DOWN["MLP Linear Down<br/>4d -> d (W_down)"]
        DOWN --> RES2["+ Residual h_out"]
    end
    BLK --> DETOK["LinearDetokenizer<br/>d -> (1, 16, 16, 5)<br/>(Also Direct Field Lens)"]
    DETOK --> EULER["Forward Euler Step<br/>X_next = (X + dX/dt)[:, -1:]"]
```

### Exact Model Dimensions (`gphyt/models/model_specs.py`)

| Variant | `hidden_dim` ($d$) | `mlp_dim` ($4d$) | `num_heads` | `num_layers` ($L$) | Total MLP Neurons | Checkpoint Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT_S` | 192 | 768 | 3 | 12 | 9,216 | 30.56 MB |
| `GPT_M` | 768 | 3,072 | 12 | 12 | 36,864 | 425.78 MB |
| `GPT_L` | 1,024 | 4,096 | 16 | 24 | 98,304 | 1,468.35 MB |
| `GPT_XL` | 1,280 | 5,120 | 16 | 32 | 163,840 | 3,035.95 MB |

## 2. Interpretability Pipeline Data Flow

1. **Data Loading & Splitting (`data_loader.py`)**: Reads curated HDF5 test files from `D:\AI\gphyt-interp\data\<dataset>` + `stats.yaml`, maps channels to `(pressure, density, temperature, vel_x, vel_y)` (converting `buoyancy -> density` on `rayleigh_benard` and `momentum / density -> velocity` on `euler_multi_quadrants_openBC`) with dataset-specific zero masking (`DATASET_FIELDS`), transposes wider grids with $(u_x \leftrightarrow u_y)$ swap, resizes spatially to `(256, 128)`, normalizes via `stats.yaml` z-score, partitions independent **trajectories** into Discovery (50%), Validation (20%), and Held-Out Test (30%) splits, and keeps `turbulent_radiative_layer_2D` (absent from GPhyT training) out of Discovery, Validation, PCA and SAE training. TRL was screened in an exploratory pilot before Experiment 1A, so it is held out but not "100% isolated". Each phase reads an explicit file allow-list (the `files` / `replication_files` lists of `CURATED_WELL_DATASETS` in `config.py`), so files added later cannot leak into earlier phases.
2. **Hooked Inference & Interventions (`hooks.py`)**: Registers PyTorch forward/backward hooks at `model.attention_blocks[L].mlp.mlp[1]` (post-GELU `a`), `mlp[0]` (pre-GELU `z`), and `norm2` (for exact linearized-LayerNorm Taylor decomposition). Supports recording, Top-$K$ / percentile-band mean-ablation, orthogonal-basis Top-$K$ controls, global & patch-localized neuron steering, and counterfactual activation patching.
3. **Physics Observables & Losses (`observables.py`)**: Computes 25 model-coordinate patch-level and global physical observables (5 raw channels, speed, kinetic energy, vorticity, $|\omega|$, enstrophy, divergence, $|\nabla\cdot\mathbf{u}|$, shear strain, $Q$-criterion, $|\nabla p|$, $|\nabla \rho|$, compression, shock index $\mathrm{ReLU}(-\nabla\cdot\mathbf{u})|\nabla p|$, buoyancy flux $\rho u_y$, vertical stratification $\partial_y \rho$, temporal rate, Laplacian high-frequency energy, boundary proximity, `coord_y`, `coord_t`) plus official per-channel GPhyT `MSE`, `NMSE`, and `VRMSE` matching vendored `gphyt/models/transformer/loss_fns.py`.
4. **Three Experimental Pillars**:
   - `sparsity.py`: Functional sparsity sweeps (1-step & 10-step rollout, with PCA on both), complement/random-$K$/orthogonal/PCA controls, and Lie-algebra matrix-exponential rotational recovery ($R = Q_0 \exp(A) \in SO(d)$, $n_{\text{null}}=1000$).
   - `census.py`, `subcircuits.py`, `eval_descriptions.py`, `sae_baseline.py`: Full neuron census (Pearson $|r|$, preregistered Spearman $|\rho|$, $>p_{95}/>p_{99}$ tail purity, kurtosis, Direct Field Lens), linearized-LayerNorm Taylor subcircuits (using exact post-GELU Jacobian `W_up^T(GELU'(z)*q)` for random directions and per-component background mean centering $\mu_j$) + Leiden modes + unpaired Mann–Whitney U tests, held-out detection AUROC & median/mean ablation-damage recovery, BatchTopK SAEs with one calibrated global inference threshold $\theta$ (Bussmann et al., 2024, §3.1; not per-latent JumpReLU) and total-variance FVU, and $L_1$ sparse linear probes.
   - `steering.py`: First-order gradient causal screening across 11 target observables $\to$ Validation shortlist freeze $\to$ Held-out dose-response, bounded multi-window 10-step rollouts, active-channel $2\times2$ spatial patch steering (+ step-3 propagation & L31 trivial-locality flag), signed Discovery-mean-clamped necessity ablation, signed same-dataset counterfactual patching, $M=30$–$100$ residual-norm-matched controls with Shapiro–Wilk normality diagnostics, zero-shot OOD transfer, and analytical PDE probes.
5. **Audit (2026-12-06) (`audit_reanalysis.py`, `audit_controls.py`, `h6_replication.py`, `audit_artifacts.py`)**: `audit_reanalysis` re-evaluates every hypothesis against the literal preregistered rule from stored results (offline; per-trajectory H1 aggregation with dataset-stratified bootstrap CIs, literal vs. amended H6 flags with the minimum attainable Holm p, exact n=4 Spearman for H3c, sign/Wilcoxon tests for H4, recovery without zero-fill for H5). `audit_controls` runs the post-hoc Run-4 controls. `h6_replication` runs the confirmatory replication of the 7 headline neurons on fresh trajectories (complete enumeration of the 5,119 other neurons in the layer, 7,500 random directions, 1,000 C5 controls, Besag-Clifford futility stopping, Holm over 7 units), checkpointing each unit and control chunk so it resumes after a restart. `audit_artifacts` turns these results into LaTeX macros, the literal-vs-amended scoreboard, the replication table, figures 7-9 and the README result blocks.
6. **Deterministic Artifact Generation (`scripts/generate_artifacts.py`)**: Reads ONLY raw `results/*.json` and `.npz` files to deterministically regenerate every figure, animation, LaTeX macro/table, Markdown summary table, and GitHub Pages JSON bundle (zero hand-typed numbers).
