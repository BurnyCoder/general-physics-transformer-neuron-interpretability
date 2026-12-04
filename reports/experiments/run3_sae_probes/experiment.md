# Run 3: Trained Baselines — Multi-Seed BatchTopK SAEs & Sparse Linear Probes on `gphyt-XL`

**Date:** 2026-12-05  
**Status:** Completed (12 BatchTopK SAEs trained across 3 depths × 3 seeds + $k$-sweep; checkpoints archived on Hugging Face)  
**Main Model:** `gphyt-XL` (`bfloat16`, Layers `6`, `16`, `27`; $d_{\text{mlp}} = 5120$, $4\times$-overcomplete $d_{\text{sae}} = 20,480$)  
**Raw Results:** [`results/run3_sae_probes_XL.json`](../../../results/run3_sae_probes_XL.json)  
**Figure:** [`reports/figures/fig5_sae_and_probes.png`](../../figures/fig5_sae_and_probes.png)  
**Trained SAE Checkpoints (HF Collection):** [`BurnyCoder/gphyt-xl-batchtopk-saes`](https://huggingface.co/BurnyCoder/gphyt-xl-batchtopk-saes)

---

## 1. Objective & Hypothesis (H4)
Following [Bussmann, Leask & Nanda (2024, arXiv:2412.06410)](https://arxiv.org/abs/2412.06410), [Cammarata (2026)](https://already-clean.goodfire.com/), and [Rosenfeld & Sonnewald (2026, arXiv:2606.11657)](https://arxiv.org/abs/2606.11657), we train **12 overcomplete BatchTopK SAEs** (3 seeds $\times$ Layers `6, 16, 27` at $k=32$, plus $k \in \{16, 32, 64\}$ sweep on `L16`) and **L1 Lasso Sparse Linear Probes** across 12 physical observables, testing:
1. **Goodfire's Near-Copy Check**: What fraction of active SAE atoms satisfy $\max_n |\cos(d_i, e_n)| > 0.80$?
2. **Unique-Direction Ablation**: Does ablating non-neuron-aligned SAE directions ($<0.70$) degrade held-out physics NMSE?
3. **Head-to-Head Comparison**: Native neurons vs. BatchTopK SAE atoms on physical selectivity and exact residual-norm-matched causal steering, plus single-neuron vs. sparse linear probe held-out $R^2$.

---

## 2. Quantitative Results (From `results/run3_sae_probes_XL.json`)

### 2.1 Multi-Seed BatchTopK SAE Audit (3 Seeds per Layer, $d_{\text{sae}} = 20,480$, $k = 32$)

| Layer | Val FVU (mean ± std) | Active Atoms / 20,480 | Mean Max $\|\cos\|$ | Near-Copy ($>0.80$) | Full SAE NMSE | Keep-Aligned (Ablate Unique) | Keep-Unique (Ablate Aligned) | Native Selectivity | SAE Selectivity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L6`** | 0.1338 ± 0.0011 | 2,733 | 0.0681 | **0.00%** | 1.0008× | 1.0205× | 1.0008× | **0.4059** (p90 0.567) | 0.1452 (p90 0.352) |
| **`L16`** | 0.0994 ± 0.0002 | 2,765 | 0.0668 | **0.00%** | **0.9962×** | 1.0020× | **0.9962×** | **0.4101** (p90 0.570) | 0.1506 (p90 0.372) |
| **`L27`** | **0.0642 ± 0.0027** | 1,228 | 0.0587 | **0.00%** | 1.0129× | 1.0366× | 1.0129× | **0.4518** (p90 0.609) | 0.1802 (p90 0.416) |

*Hyperparameter $k$-sweep on `L16`*: `k=16` (`val_fvu=0.1127`, 1,238 active, `full=0.9934×`), `k=32` (`val_fvu=0.0991`, 2,546 active, `full=0.9955×`), `k=64` (`val_fvu=0.0874`, 3,797 active, `full=0.9946×`). Across ALL 12 trained SAEs, zero near-copy atoms (`0.00%`) emerged!

### 2.2 Sparse Linear Probes vs. Best Single Native Neuron (Held-Out Test $R^2$, `L16`)

| Physical Observable | Best Single Native Neuron $R^2$ | Sparse Lasso Probe $R^2$ | Nonzero Probe Neurons (`nnz`) |
| :--- | :---: | :---: | :---: |
| `vel_y` | +0.6201 | **+0.9639** | 64 |
| `buoyancy_flux` | +0.7464 | **+0.9524** | 70 |
| `vel_x` | -0.0195 | **+0.8985** | 81 |
| `vorticity` | +0.0765 | **+0.8041** | 95 |
| `temporal_rate` | -0.1011 | **+0.4948** | 68 |
| `kinetic_energy` | -0.3480 | **+0.3393** | 61 |
| **12-Observable Mean (`L6 / L16 / L27`)** | `-1.10 / -0.30 / -1.76` | **`+0.519 / +0.587 / +0.326`** | `73.1 / 73.0 / 65.8` |

---

## 3. H4 Verdict & Key Synthesis: **FALSIFIES GOODFIRE'S NEAR-COPY CLAIM, REVEALS COMPLEMENTARY REPRESENTATIONAL DIVISION OF LABOR**

1. **Goodfire's ~88% Near-Copy Finding Does NOT Transfer to Dense-GELU Continuum Physics (`0.00%` Near-Copies)**:
   - Across all 9 multi-seed SAEs and all 3 $k$-sweep SAEs, active SAE atoms have mean $\max_n |\cos(d_i, e_n)| \approx 0.06–0.07$ (`0.00%` above `0.80`), yet reconstruct 5,120-D MLP activations with **`FVU = 0.064–0.134`** and **lossless physics replacement (`0.996×–1.013×` NMSE)** using only 1,228–2,765 dense multi-neuron fluid-mode atoms.
2. **Native Neurons Beat BatchTopK SAEs by 2.5×–2.8× on Population Physical Selectivity**:
   - Mean peak observable correlation across active units is **`0.406–0.452`** for native neurons vs. **`0.145–0.180`** for BatchTopK SAE atoms across all three depths.
3. **Gradient-Screened Native Neurons vs. Correlation-Selected SAEs on Causal Steering**:
   - When selecting units by linear correlation (`r`) in `L27`, SAE atoms outperform correlation-picked native neurons (`vel_y`: SAE `spec=4.44` vs. correlation-picked native `N1327` `spec=1.66`; `vel_x`: `0.86 vs 0.00`).
   - **Crucially**, however, our Experiment 1A **gradient-screened** native neuron in the exact same layer (`L27 N792 -> vel_y`) achieves **`spec = 29.7` (`6.7×` higher specificity than the best L27 SAE atom `4.44`!)**—proving that *how* you discover causal knobs (gradient sensitivity vs. passive correlation) matters far more than switching bases!
4. **Distributed Linear Readout (`arXiv:2606.11657`)**:
   - Decoding exact continuous fields (`vel_x, vel_y, vorticity, buoyancy_flux`) linearly to $R^2 = 0.80–0.96$ requires ~64–95 coordinated neurons (Sparse Lasso Probe), directly confirming Rosenfeld & Sonnewald's finding on distributed continuum-physics readout—coexisting peacefully with sparse causal single-neuron control handles!

## 4. Layman Summary
We trained 12 Sparse Autoencoders (SAEs) and Sparse Linear Probes across early, middle, and late layers of `gphyt-XL` to compare them head-to-head against raw native neurons. Unlike language models—where Goodfire found ~88% of SAE features merely copied single neurons—in our physics AI **0.0%** of SAE features copied single neurons; instead, the SAEs learned ~1,200–2,700 blended multi-neuron "flow patterns" that accurately compress the fluid state. Yet raw native neurons were **2.5×–2.8× more physically selective on average**, and our gradient-discovered single native neurons steered fluid velocity **6.7× more cleanly** than the best SAE feature in the same layer, while accurately *reading out* fluid fields required combining ~70 neurons via sparse linear probes.
