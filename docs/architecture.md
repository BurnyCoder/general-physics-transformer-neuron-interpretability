# Architecture & Data Flow Documentation

## 1. Target Model Architecture: General Physics Transformer (GPhyT)

Vendored verbatim from [FloWsnr/General-Physics-Transformer](https://github.com/FloWsnr/General-Physics-Transformer) ([Wiesner et al., 2025, arXiv:2509.13805](https://arxiv.org/abs/2509.13805)):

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

1. **Data Loading & Splitting (`data_loader.py`)**: Reads curated HDF5 test files from `D:\AI\gphyt-interp\data\<dataset>` + `stats.yaml`, maps channels to `(pressure, density, temperature, vel_x, vel_y)` with dataset-specific zero masking (`DATASET_FIELDS`), resizes spatially to `(256, 128)`, normalizes identically to `PhysicsDataset`, and partitions independent **trajectories** into Discovery (50%), Validation (20%), and Held-Out Test (30%) splits.
2. **Hooked Inference & Interventions (`hooks.py`)**: Registers PyTorch forward/backward hooks at `model.attention_blocks[L].mlp.mlp[1]` (post-GELU `a`), `mlp[0]` (pre-GELU `z`), and `norm2` (for exact linearized-LayerNorm Taylor decomposition). Supports recording, Top-$K$ / percentile-band mean-ablation, orthogonal-basis Top-$K$ controls, global & patch-localized neuron steering, and counterfactual activation patching.
3. **Physics Observables (`observables.py`)**: Computes 25 exact patch-level and global physical observables (kinematics, vorticity, enstrophy, divergence, shear strain, Q-criterion, shock index, buoyancy flux, temporal rate, spectral energy, conservation residuals) directly from the 5D physical tensors.
4. **Three Experimental Pillars**:
   - `sparsity.py`: Functional sparsity sweeps, complement/random-$K$/orthogonal/PCA controls, and Cayley rotational recovery.
   - `census.py`, `subcircuits.py`, `eval_descriptions.py`, `sae_baseline.py`: Full neuron census, Direct Field Lens, linearized-LayerNorm Taylor subcircuits + Leiden modes, held-out detection AUROC & ablation-damage recovery, BatchTopK SAEs, and sparse linear probes.
   - `steering.py`: First-order gradient causal screening $\to$ Validation shortlist freeze $\to$ Held-out dose-response, 10–25 step rollouts, $2\times2$ spatial patch steering, necessity ablation, counterfactual patching, $M=30$ norm-matched controls, and zero-shot OOD transfer.
5. **Deterministic Artifact Generation (`scripts/generate_artifacts.py`)**: Reads ONLY raw `results/*.json`, `.csv`, and `.npz` files to regenerate every figure, animation, LaTeX macro/table, README table, and GitHub Pages JSON bundle.
