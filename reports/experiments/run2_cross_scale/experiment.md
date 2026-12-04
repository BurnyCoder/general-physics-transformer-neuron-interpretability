# Run 2: Cross-Scale Cleanliness Across 100× Parameter Span (`gphyt-S` $\to$ `M` $\to$ `L` $\to$ `XL`)

**Date:** 2026-12-05  
**Status:** Completed  
**Models:** Official `gphyt-S` (7.99M), `gphyt-M` (111.60M), `gphyt-L` (384.89M), `gphyt-XL` (795.81M) in `bfloat16`  
**Raw Results:** [`run2_scale_S.json`](../../../results/run2_scale_S.json), [`run2_scale_M.json`](../../../results/run2_scale_M.json), [`run2_scale_L.json`](../../../results/run2_scale_L.json), [`run2_scale_XL.json`](../../../results/run2_scale_XL.json)  
**Figure:** [`fig4_cross_scale.png`](../../figures/fig4_cross_scale.png)

---

## 1. Objective & Hypothesis (H3c)
Directly tests Goodfire's scaling claim ([Cammarata, 2026](https://already-clean.goodfire.com/)) across **two full orders of magnitude of model scale** (7.99M $\to$ 795.81M parameters, 9,216 $\to$ 163,840 MLP neurons) on identical held-out splits (`9` independent trajectories, `18` balanced windows across `rayleigh_benard`, `shear_flow`, and `turbulent_radiative_layer_2D`).

## 2. Quantitative Scaling Table (Auto-Generated From `results/run2_scale_*.json`)

| Variant | Params (M) | MLP Neurons | Intact NMSE | Native Top-5% | Orth-$Q$ Top-5% | Native Top-10% | Orth-$Q$ Top-10% | $Q$/Native Gap @ 10% | Native Top-20% | Orth-$Q$ Top-20% | Median Kurtosis | Mean Native $\|r\|$ | Mean Rand $\|r\|$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S`** | 7.99 | 9,216 | 0.04148 | 12.169× | 48.698× | 3.365× | 31.416× | **9.34×** | 1.608× | 11.398× | 8.60 | 0.3945 | 0.4049 |
| **`M`** | 111.60 | 36,864 | 0.04071 | 5.369× | 36.107× | 2.290× | 15.167× | 6.62× | 1.220× | 5.755× | 10.76 | 0.3850 | 0.3993 |
| **`L`** | 384.89 | 98,304 | 0.04266 | 3.855× | 9.711× | 1.585× | 5.343× | 3.37× | 1.067× | 2.782× | 10.61 | 0.3840 | 0.3978 |
| **`XL`** | 795.81 | 163,840 | 0.04582 | **3.243×** | 8.028× | **1.377×** | 3.991× | **2.90×** | **0.973×** | 2.187× | 8.90 | 0.3950 | 0.4057 |

## 3. H3c Verdict: **CONFIRMED ON FUNCTIONAL SPARSITY ($\rho = +1.000$), NUANCED ON PRIVILEGED-BASIS GAP & LINEAR SELECTIVITY**
1. **Perfect Monotonic Sparsity Scaling ($\rho = +1.000$)**: At every single sparsity level tested (`5%`, `10%`, `20%`), Native Top-$K$ degradation falls strictly monotonically with parameter count (`Top-10%`: `3.365× -> 2.290× -> 1.585× -> 1.377×`; `Top-20%`: `1.608× -> 1.220× -> 1.067× -> 0.973×`, crossing below `1.0×` intact error at `XL`!). Only `gphyt-XL` achieves `< 1.5×` error when 90% of activations are ablated (`1.377×`).
2. **Important Counter-Finding (Why Wider Models Also Buffer Rotations)**: Random orthogonal $Q$ degradation *also* drops sharply with scale (`31.42× -> 15.17× -> 5.34× -> 3.99×`), so the *relative* Orth-$Q$/Native ratio narrows monotonically from **`9.34×` (`S`) to `2.90×` (`XL`)** ($\rho = -1.000$). Even at 796M parameters, native neurons retain a nearly **3× causal advantage over arbitrary orthogonal bases**, while mean global linear selectivity (`0.384–0.395`) remains flat across all 4 scales ($\rho = +0.200$).

## 4. Layman Summary
Comparing all four sizes of GPhyT—from Tiny (`S`, 8M parameters) to Extra-Large (`XL`, 796M parameters)—reveals a textbook scaling law: **the bigger the physics AI gets, the cleaner and more sparse its neurons become.** When we turn off 90% of activations, the smallest model's error triples (`3.37×`), whereas the largest model (`XL`) barely flinches (`1.38×`)—and at 80% turned off, `XL` is actually slightly *more* accurate (`0.973×`) than when all neurons are on!
