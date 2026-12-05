# Run 0 Learnings: Hardware Fit, Data Orientation, Euler Velocity Conversion, and Statistical Power Audits

## Key Technical Discoveries & Fixes
1. **Why `gphyt-XL` fits on 8 GB VRAM with massive headroom (2.334 GB peak)**:
   - Setting `requires_grad_(False)` on all 795.8M parameters while keeping `requires_grad_(True)` only on the input prompt `(1, 4, 256, 128, 5)` and calling `out.retain_grad()` on post-GELU activations allows full 32-layer exact backward attribution without allocating weight gradients or optimizer states.
   - **Pitfall fixed**: PyTorch 2.11 raised `RuntimeError: Invalid device argument` on `torch.cuda.reset_peak_memory_stats(device)` before CUDA context initialization; adding `torch.cuda.init()` resolved it cleanly.
2. **Coordinate axis & vector orientation bug caught via source audit + empirical ablation**:
   - Reading `third_party/General-Physics-Transformer/gphyt/data/phys_dataset.py` (L233–242) revealed GPhyT maps tensor `dim 1` (size 256) to the $x$-axis (`vel_x`, ch 3) and `dim 2` (size 128) to the $y$-axis (`vel_y`, ch 4).
   - For rectangular Well datasets whose native grid is wider along `dim 2` (`shear_flow` `256x512`, `turbulent_radiative_layer_2D` `128x384`), aligning the long axis with GPhyT's `256` axis (`transpose_if_wider=True`) and swapping `vel_x <-> vel_y` improved `shear_flow` 1-step MSE by **20×** (`0.000486 -> 0.000025`).
3. **Euler HDF5 Momentum-to-Velocity Conversion (Caught During Independent Audit)**:
   - Downloading the 4th preregistered Well dataset (`euler_multi_quadrants_openBC`, `chunk_40`, 5.05 GB) revealed that The Well stores `t1_fields/momentum` ($\rho\mathbf{u}$), not `t1_fields/velocity`. Computing $\mathbf{u} = \mathbf{m}/\rho$ and scaling `stats.yaml` momentum mean/std by mean density cut GPhyT-XL 1-step NMSE `3.4×` vs. raw momentum (`0.00795` vs. `0.02693`) and `50,000×` vs. zero velocity, achieving `0.107×` persistence on 3 held-out trajectories.
4. **Quiescent-Frame Per-Channel NMSE Singularity (Caught During Independent Audit)**:
   - On `rayleigh_benard` at $t_0 = 0$, $u_x = u_y \equiv 0$ (`power = 0.0`), causing official per-channel NMSE (`mse_c / (power_c + 1e-6)`) to spike to `1.364` despite exact MSE `0.000994` (`0.051×` persistence). Sparsity/SAE comparisons therefore use well-conditioned total-field-energy NMSE (`nmse_pooled`) as primary ratio alongside official per-channel NMSE, exact MSE, and per-dataset ratios, and sample trajectory midpoints for 10-step rollouts.
5. **Strict Zero-Shot OOD Isolation & Statistical Power ($N_{\text{test}}=18$)**:
   - Enforced 100% isolation of `turbulent_radiative_layer_2D` (all 9 trajectories strictly excluded from Discovery/Validation across EVERY phase, not only Run 1A) and expanded held-out sparsity evaluation to $N_{\text{test}}=18$ trajectories (`4 RB + 2 SF + 3 Euler + 9 OOD TRL`), shattering the $n=9$ Holm–Bonferroni power floor ($7/2^{18} = 2.67\times 10^{-5} \ll 0.01$).
