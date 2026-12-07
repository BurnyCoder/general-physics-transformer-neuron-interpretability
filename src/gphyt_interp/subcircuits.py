"""
Pillar 2B: Linearized-LayerNorm first-order Taylor subcircuit attribution & Leiden mode clustering.

Global context:
    Exact mathematical adaptation of Goodfire's `Methods: Subcircuit and Mode Methods`
    (Tigges et al., 2026) from RMSNorm+SwiGLU to GPhyT's `LayerNorm + GELU`:
      1. Linearize `LayerNorm2` at each firing's actual scale `s_t` and centering
         matrix `P = I - (1/d) 1 1^T`, decomposing `z_{L,n}(t)` EXACTLY into
         upstream additive writes (tokenizer + attention blocks + earlier MLP neurons).
      2. Subtract layer-mean baseline `mu_j`, split into supporting drivers `delta_j`
         and opposing suppressors `omega_j`, TF-IDF + L2 normalize, build k-NN
         cosine graph, and run Leiden community detection to count computational modes.
      3. Measure downstream reader localization (Gini concentration of first-order
         effects on later-layer MLP neurons) and tail narrowing vs. matched
         random orthogonal directions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import igraph as ig
import leidenalg
import numpy as np
import torch
import torch.nn as nn

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import get_mlp_modules, random_orthogonal_matrix, temporary_hooks
from gphyt_interp.stats import (
    bootstrap_median_ci,
    gini_coefficient,
    paired_bootstrap_ci,
    unpaired_mannwhitney_and_effect,
)


def _gelu_derivative(z: torch.Tensor) -> torch.Tensor:
    """Exact first derivative of Gaussian Error Linear Unit: `Phi(z) + z * phi(z)`."""
    phi = torch.exp(-0.5 * z.pow(2)) / np.sqrt(2.0 * np.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / np.sqrt(2.0)))
    return cdf + z * phi


def linearized_layernorm_vector(
    h_pre: torch.Tensor,
    norm2: nn.LayerNorm,
    w_up_vec: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Compute exact linearized functional `v` and effective bias `b_eff` for a single token.

    Local explanation:
        PyTorch `nn.LayerNorm` normalizes using biased variance (`unbiased=False`)
        plus `norm2.eps`. Freezing `s = sqrt(Var(h_pre) + eps)` gives
        `v = P (gamma * w_up) / s` where `P x = x - mean(x)`, satisfying the
        exact identity `v^T h_pre + w_up^T beta = w_up^T LayerNorm(h_pre)`.
    """
    h = h_pre.float()
    gamma = norm2.weight.detach().float().to(h.device)
    beta = norm2.bias.detach().float().to(h.device)
    w = w_up_vec.detach().float().to(h.device)

    var = h.var(dim=-1, unbiased=False)
    scale = torch.sqrt(var + norm2.eps)
    gw = gamma * w
    # Apply symmetric mean-centering projection P = I - (1/d) 1 1^T.
    v = (gw - gw.mean(dim=-1, keepdim=True)) / scale.unsqueeze(-1)
    bias_from_beta = float(torch.dot(w, beta).item())
    return v, bias_from_beta


def decompose_preactivation_exact(
    model: nn.Module,
    writes: Dict[str, Any],
    layer: int,
    token_coords: Tuple[int, int, int, int],
    w_up_vec: torch.Tensor,
    b_up_scalar: float,
) -> Dict[str, Any]:
    """Decompose pre-activation `z = w_up^T LayerNorm2(h_att) + b_up` into exact upstream contributions.

    Global context:
        Upstream residual stream at `(b, t, hp, wp)` is strictly:
        `h_att[L] = tok + sum_{l=0..L} att[l] + sum_{l=0..L-1} (mlp_down_bias[l] + sum_j a[l,j] W_down[l][:, j])`.
        Returning both the exact vector of per-component contributions `c_u` and
        the reconstruction error `|sum(c_u) + b_total - z_actual|` checks attribution
        leakage: `< 1e-4` in fp32 (`tests/test_subcircuits.py`), but on the bf16
        gphyt-XL activation caches the stored `max_taylor_rec_err` reaches ~0.08
        (`results/run1_subcircuits_XL.json`, audit 2026-12-06), i.e. the decomposition
        is approximate at bf16 precision.
    """
    b, t, hp, wp = token_coords
    norm2, _, _, _ = get_mlp_modules(model, layer)
    h_pre = writes["pre_norm2"][layer][b, t, hp, wp].float()
    v, b_beta = linearized_layernorm_vector(h_pre, norm2, w_up_vec)

    contrib_values: List[torch.Tensor] = []
    # 1. Tokenizer + positional encoding contribution (scalar).
    c_tok = torch.dot(v, writes["tok"][b, t, hp, wp].float()).unsqueeze(0)
    contrib_values.append(c_tok)

    # 2. Upstream attention block writes l = 0..layer.
    att_contribs = [torch.dot(v, writes["att"][l][b, t, hp, wp].float()) for l in range(layer + 1)]
    contrib_values.append(torch.stack(att_contribs))

    # 3. Upstream MLP individual neuron writes for l = 0..layer-1, plus MLP down biases.
    b_down_sum = 0.0
    for l in range(layer):
        _, _, _, down_l = get_mlp_modules(model, l)
        w_dev = down_l.weight.device
        v_w = v.to(device=w_dev, dtype=torch.float32)
        if down_l.bias is not None:
            b_down_sum += float(torch.dot(v_w, down_l.bias.detach().float()).item())
        a_l = writes["mlp_post"][l][b, t, hp, wp].float()  # (d_mlp,) on CPU
        # Fast GPU matvec transferring only 5 KB vector in and 20 KB vector out (exact fp32).
        proj = torch.matmul(v_w, down_l.weight.detach().float()).cpu()  # (d_mlp,)
        contrib_values.append(a_l * proj)

    all_c = torch.cat(contrib_values, dim=0)
    total_bias = b_up_scalar + b_beta + b_down_sum
    z_reconstructed = float(all_c.sum().item() + total_bias)
    # Compute exact float32 LayerNorm reference on CPU/same device (matching fp32 linearized math).
    gamma_f = norm2.weight.detach().float().to(h_pre.device)
    beta_f = norm2.bias.detach().float().to(h_pre.device)
    h_norm = (h_pre - h_pre.mean()) / torch.sqrt(h_pre.var(unbiased=False) + norm2.eps) * gamma_f + beta_f
    z_actual = float(torch.dot(w_up_vec.float().to(h_pre.device), h_norm).item() + b_up_scalar)
    return {
        "contributions": all_c.cpu(),
        "total_bias": total_bias,
        "z_reconstructed": z_reconstructed,
        "z_actual": z_actual,
        "reconstruction_abs_err": abs(z_reconstructed - z_actual),
    }


def compute_downstream_reader_effects(
    model: nn.Module,
    writes: Dict[str, Any],
    layer: int,
    token_coords: Tuple[int, int, int, int],
    write_vec_residual: torch.Tensor,
    max_layer: int,
) -> np.ndarray:
    """First-order downstream effect `r_k` of a unit's residual write on later-layer MLP neurons.

    Local explanation:
        Mirrors Goodfire §Methods `Readers`: projects the unit's residual write
        through each later layer's linearized LayerNorm2 and `W_up`, weighted by
        the local GELU derivative `GELU'(z_{L',k})`.
    """
    b, t, hp, wp = token_coords
    w_res = write_vec_residual.detach().float()
    effects: List[torch.Tensor] = []

    for l_next in range(layer + 1, max_layer + 1):
        norm2, up_lin, _, _ = get_mlp_modules(model, l_next)
        h_pre = writes["pre_norm2"][l_next][b, t, hp, wp].float()
        z_next = writes["pre_gelu"][l_next][b, t, hp, wp].float()

        w_dev = up_lin.weight.device
        gamma = norm2.weight.detach().float().cpu()
        scale = torch.sqrt(h_pre.var(unbiased=False) + norm2.eps)
        # Apply P = I - (1/d) 1 1^T to w_res, scale by gamma / scale, then W_up @ . on weight device.
        w_centered = (w_res - w_res.mean()) * (gamma / scale)
        dz_next = torch.matmul(up_lin.weight.detach().float(), w_centered.to(device=w_dev, dtype=torch.float32)).cpu()
        # Exact derivative of Gaussian Error Linear Unit: Phi(z) + z * phi(z).
        gelu_prime = _gelu_derivative(z_next)
        effects.append((dz_next * gelu_prime).abs())

    if not effects:
        return np.zeros(1, dtype=np.float32)
    return torch.cat(effects, dim=0).numpy().astype(np.float32)


def cluster_firing_profiles_leiden(
    driver_profiles: np.ndarray,
    suppressor_profiles: np.ndarray,
    k_neighbors: int = 8,
    resolution: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """TF-IDF + L2 normalize driver/suppressor profiles and count computational modes via Leiden.

    Local explanation:
        Follows Goodfire §Methods (`Weighting` & `Community detection`):
        applies IDF weighting `log((1 + N) / (1 + df_j)) + 1` to both driver
        and suppressor blocks, L2-normalizes each block, concatenates them into
        unit vectors, builds a k-NN cosine similarity graph, and partitions it
        with `leidenalg.RBConfigurationVertexPartition`.
    """
    n_firings = driver_profiles.shape[0]
    if n_firings < 6:
        return {"n_modes": 1, "dominant_mode_frac": 1.0, "mode_labels": [0] * n_firings, "modularity": 0.0}

    def _tfidf_l2(mat: np.ndarray) -> np.ndarray:
        df = (mat > 0).sum(axis=0)
        idf = np.log((1.0 + n_firings) / (1.0 + df)) + 1.0
        weighted = mat * idf[None, :]
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        return np.where(norms > 1e-12, weighted / np.maximum(norms, 1e-12), 0.0)

    phi = np.concatenate([_tfidf_l2(driver_profiles), _tfidf_l2(suppressor_profiles)], axis=1)
    phi_norm = np.linalg.norm(phi, axis=1, keepdims=True)
    phi = np.where(phi_norm > 1e-12, phi / np.maximum(phi_norm, 1e-12), 0.0)

    sim = phi @ phi.T
    np.fill_diagonal(sim, -1.0)
    k_eff = min(k_neighbors, n_firings - 1)

    edges: List[Tuple[int, int]] = []
    weights: List[float] = []
    seen = set()
    for i in range(n_firings):
        nbrs = np.argpartition(sim[i], -k_eff)[-k_eff:]
        for j in nbrs:
            w = float(sim[i, j])
            if w <= 0.0:
                continue
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
                weights.append(w)

    if not edges:
        return {"n_modes": 1, "dominant_mode_frac": 1.0, "mode_labels": [0] * n_firings, "modularity": 0.0}

    g = ig.Graph(n=n_firings, edges=edges, directed=False)
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=resolution,
        seed=seed,
    )
    labels = list(part.membership)
    counts = np.bincount(labels)
    # Count meaningful modes carrying >= 5% of firings (excluding tiny singleton noise).
    meaningful = int(np.sum(counts >= max(2, int(0.05 * n_firings))))
    return {
        "n_modes": max(1, meaningful),
        "n_raw_communities": int(len(counts)),
        "dominant_mode_frac": float(counts.max() / n_firings),
        "mode_labels": labels,
        "modularity": float(part.modularity),
    }


@torch.inference_mode()
def analyze_subcircuits_and_modes(
    model: nn.Module,
    windows: Sequence[TrajectoryWindow],
    target_layer: int,
    neuron_indices: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    n_firings_per_unit: int = 32,
    top_k_inputs: int = 128,
    seed: int = 42,
    unit_groups: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compare computational modes, tail narrowing, and reader Gini of native neurons vs. random directions.

    Global context:
        Runs the exact same signed-tail firing harvest, linearized-LayerNorm
        first-order Taylor input attribution (through the local GELU Jacobian
        `diag(GELU'(z)) @ q` for post-GELU random directions), per-component
        background-mean centering (`mu_j`), Leiden mode clustering, and
        downstream reader Gini (probing the next 2 downstream blocks
        `target_layer+1..min(L-1, target_layer+2)`) on `neuron_indices` AND on
        an equal number of independently sampled Haar-random orthogonal
        directions, compared via unpaired Mann-Whitney U tests (with separate
        unbiased-subset reporting when `unit_groups` splits `top` vs `rand`).
    """
    n_layers = len(model.attention_blocks)
    _, up_lin, _, down_lin = get_mlp_modules(model, target_layer)
    d_mlp = up_lin.out_features
    n_units = len(neuron_indices)
    groups = list(unit_groups) if unit_groups is not None else ["native"] * n_units

    # Sample `n_units` Haar-random unit directions in post-GELU space (Mezzadri, 2007).
    q_rand = random_orthogonal_matrix(d_mlp, seed=seed + 101 * target_layer, device=torch.device("cpu"))[:, :n_units]
    w_up_all = up_lin.weight.detach().float().cpu()  # (d_mlp, d_model)
    b_up_all = up_lin.bias.detach().float().cpu() if up_lin.bias is not None else torch.zeros(d_mlp)
    w_down_all = down_lin.weight.detach().float().cpu()  # (d_model, d_mlp)

    # Pass 1: Collect activations across all windows to locate top firings per native neuron & random dir.
    native_acts_all: List[torch.Tensor] = []
    rand_acts_all: List[torch.Tensor] = []
    win_ds_ids: List[int] = []
    ds_names = sorted({w.dataset_name for w in windows})
    ds_map = {n: i for i, n in enumerate(ds_names)}

    for win in windows:
        x = win.x.unsqueeze(0).to(device=device, dtype=dtype)
        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=[target_layer], store_pre_gelu=False, to_cpu=True)
            _ = model(x)
        a_flat = cache["post"][target_layer].reshape(-1, d_mlp).float()  # (512, d_mlp)
        native_acts_all.append(a_flat[:, list(neuron_indices)])
        rand_acts_all.append(a_flat @ q_rand)
        win_ds_ids.extend([ds_map[win.dataset_name]] * a_flat.shape[0])

    nat_mat = torch.cat(native_acts_all, dim=0)  # (N_tok, n_units)
    rnd_mat = torch.cat(rand_acts_all, dim=0)
    ds_arr = np.asarray(win_ds_ids, dtype=np.int32)
    n_tok_per_win = native_acts_all[0].shape[0]

    # Determine token grid shape (T_p, H_p, W_p) from one dummy forward pass shape.
    x0 = windows[0].x.unsqueeze(0).to(device=device, dtype=dtype)
    with temporary_hooks(model) as hm:
        c0 = hm.record_mlp_activations(layers=[target_layer], to_cpu=True)
        _ = model(x0)
    _, tp, hp, wp, _ = c0["post"][target_layer].shape

    def _flat_to_win_coords(flat_idx: int) -> Tuple[int, Tuple[int, int, int, int]]:
        w_idx = flat_idx // n_tok_per_win
        rem = flat_idx % n_tok_per_win
        ti = rem // (hp * wp)
        rem2 = rem % (hp * wp)
        hi = rem2 // wp
        wi = rem2 % wp
        return int(w_idx), (0, int(ti), int(hi), int(wi))

    # Select top signed upper-tail firings for BOTH native neurons and random directions
    # (Haar symmetry q ~ -q means signed top-k matches native single-tail selection without mixing +/- tails).
    k_fire = min(n_firings_per_unit, nat_mat.shape[0])
    nat_top_idx = torch.topk(nat_mat, k=k_fire, dim=0).indices.T.numpy()  # (n_units, k_fire)
    rnd_top_idx = torch.topk(rnd_mat, k=k_fire, dim=0).indices.T.numpy()

    # Gather unique windows needed for Pass 2 exact residual-write decomposition.
    needed_wins = sorted({int(idx // n_tok_per_win) for idx in np.concatenate([nat_top_idx.ravel(), rnd_top_idx.ravel()])})
    win_writes: Dict[int, Dict[str, Any]] = {}
    max_record_layer = min(n_layers - 1, target_layer + 2)
    for wi in needed_wins:
        x = windows[wi].x.unsqueeze(0).to(device=device, dtype=dtype)
        with temporary_hooks(model) as hm:
            wr = hm.record_residual_writes(max_layer=max_record_layer)
            _ = model(x)
        # Move recorded writes to CPU float32 immediately to protect 8 GB VRAM.
        win_writes[wi] = {
            "tok": wr["tok"].cpu(),
            "att": {k: v.cpu() for k, v in wr["att"].items()},
            "mlp_post": {k: v.cpu() for k, v in wr["mlp_post"].items()},
            "pre_norm2": {k: v.cpu() for k, v in wr["pre_norm2"].items()},
            "pre_gelu": {k: v.cpu() for k, v in wr["pre_gelu"].items()},
        }

    # Build a deterministic background token pool across `needed_wins` to estimate true
    # per-component background mean contributions `mu_j` (Goodfire §Methods, Tigges et al., 2026).
    rng_bg = np.random.default_rng(seed + 709 * target_layer)
    bg_flat_pool: List[Tuple[int, Tuple[int, int, int, int]]] = []
    n_bg_tokens = min(16, len(needed_wins) * n_tok_per_win)
    bg_wins = [needed_wins[int(i)] for i in np.linspace(0, len(needed_wins) - 1, min(len(needed_wins), n_bg_tokens), dtype=int)]
    for bwi in bg_wins:
        tok_local = int(rng_bg.integers(0, n_tok_per_win))
        _, coords_bg = _flat_to_win_coords(bwi * n_tok_per_win + tok_local)
        bg_flat_pool.append((bwi, coords_bg))

    def _profile_units(top_indices: np.ndarray, is_native: bool) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for u_i in range(n_units):
            if is_native:
                n_idx = int(neuron_indices[u_i])
                w_vec_fixed = w_up_all[n_idx]
                b_val_fixed = float(b_up_all[n_idx].item())
                w_down_vec = w_down_all[:, n_idx]
                mat_col = nat_mat[:, u_i].numpy()
            else:
                q_col = q_rand[:, u_i]  # (d_mlp,)
                w_down_vec = torch.matmul(w_down_all, q_col)
                mat_col = rnd_mat[:, u_i].numpy()

            def _effective_read(wi: int, coords: Tuple[int, int, int, int]) -> Tuple[torch.Tensor, float]:
                if is_native:
                    return w_vec_fixed, b_val_fixed
                # Exact first-order post-GELU chain rule for random direction `q^T GELU(z)`:
                # d(q^T GELU(z)) / d(LN2(h)) = W_up^T (GELU'(z) * q).
                b_i, t_i, h_i, w_i = coords
                z_tok = win_writes[wi]["pre_gelu"][target_layer][b_i, t_i, h_i, w_i].float()
                g_q = _gelu_derivative(z_tok) * q_col
                return torch.matmul(g_q, w_up_all), float(torch.dot(g_q, b_up_all).item())

            # Estimate per-component background mean `mu_j` across background tokens.
            bg_cs = []
            for bwi, bg_coords in bg_flat_pool:
                w_bg, b_bg = _effective_read(bwi, bg_coords)
                dec_bg = decompose_preactivation_exact(model, win_writes[bwi], target_layer, bg_coords, w_bg, b_bg)
                bg_cs.append(dec_bg["contributions"].numpy())
            mu_vec = np.mean(np.stack(bg_cs, axis=0), axis=0) if bg_cs else 0.0

            drivers = []
            suppressors = []
            reader_ginis = []
            max_rec_err = 0.0
            for flat_i in top_indices[u_i]:
                wi, coords = _flat_to_win_coords(int(flat_i))
                w_vec, b_val = _effective_read(wi, coords)
                dec = decompose_preactivation_exact(model, win_writes[wi], target_layer, coords, w_vec, b_val)
                max_rec_err = max(max_rec_err, dec["reconstruction_abs_err"])
                c = dec["contributions"].numpy()
                # Exact Goodfire §Methods centering: supporting drivers = max(c_j - mu_j, 0),
                # opposing suppressors = max(mu_j - c_j, 0).
                drv = np.maximum(c - mu_vec, 0.0)
                sup = np.maximum(mu_vec - c, 0.0)
                if len(drv) > top_k_inputs:
                    # Zero out everything outside top-K strongest inputs per firing.
                    keep_d = np.argpartition(drv, -top_k_inputs)[-top_k_inputs:]
                    d_sparse = np.zeros_like(drv)
                    d_sparse[keep_d] = drv[keep_d]
                    drv = d_sparse
                    keep_s = np.argpartition(sup, -top_k_inputs)[-top_k_inputs:]
                    s_sparse = np.zeros_like(sup)
                    s_sparse[keep_s] = sup[keep_s]
                    sup = s_sparse
                drivers.append(drv)
                suppressors.append(sup)

                if target_layer < max_record_layer:
                    r_eff = compute_downstream_reader_effects(
                        model, win_writes[wi], target_layer, coords, w_down_vec, max_record_layer
                    )
                    reader_ginis.append(gini_coefficient(r_eff))

            cl = cluster_firing_profiles_leiden(np.stack(drivers), np.stack(suppressors), seed=seed)

            # Tail narrowing test: dominant physics-dataset purity at signed upper p99 vs p90.
            q90 = np.quantile(mat_col, 0.90)
            q99 = np.quantile(mat_col, 0.99)
            purity_90 = float(np.bincount(ds_arr[mat_col >= q90], minlength=len(ds_names)).max() / max(1, (mat_col >= q90).sum()))
            purity_99 = float(np.bincount(ds_arr[mat_col >= q99], minlength=len(ds_names)).max() / max(1, (mat_col >= q99).sum()))

            rows.append(
                {
                    "unit_id": int(neuron_indices[u_i]) if is_native else int(u_i),
                    "group": groups[u_i] if is_native else "random_dir",
                    "n_modes": cl["n_modes"],
                    "dominant_mode_frac": cl["dominant_mode_frac"],
                    "modularity": cl["modularity"],
                    "reader_gini_mean": float(np.mean(reader_ginis)) if reader_ginis else 0.0,
                    "regime_purity_p90": purity_90,
                    "regime_purity_p99": purity_99,
                    "tail_narrowing_delta": float(purity_99 - purity_90),
                    "max_taylor_rec_err": float(max_rec_err),
                }
            )
        return rows

    native_rows = _profile_units(nat_top_idx, is_native=True)
    rand_rows = _profile_units(rnd_top_idx, is_native=False)

    def _build_summary(nat_sub: List[Dict[str, Any]], rnd_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n_native": len(nat_sub),
            "n_random": len(rnd_sub),
            "native_modes_mean": paired_bootstrap_ci([r["n_modes"] for r in nat_sub]),
            "random_modes_mean": paired_bootstrap_ci([r["n_modes"] for r in rnd_sub]),
            "native_dominant_mode_frac": paired_bootstrap_ci([r["dominant_mode_frac"] for r in nat_sub]),
            "random_dominant_mode_frac": paired_bootstrap_ci([r["dominant_mode_frac"] for r in rnd_sub]),
            "native_reader_gini": paired_bootstrap_ci([r["reader_gini_mean"] for r in nat_sub]),
            "random_reader_gini": paired_bootstrap_ci([r["reader_gini_mean"] for r in rnd_sub]),
            "native_reader_gini_median": bootstrap_median_ci([r["reader_gini_mean"] for r in nat_sub]),
            "random_reader_gini_median": bootstrap_median_ci([r["reader_gini_mean"] for r in rnd_sub]),
            "native_tail_narrowing": paired_bootstrap_ci([r["tail_narrowing_delta"] for r in nat_sub]),
            "random_tail_narrowing": paired_bootstrap_ci([r["tail_narrowing_delta"] for r in rnd_sub]),
            "stat_modes_native_vs_random": unpaired_mannwhitney_and_effect(
                [r["n_modes"] for r in nat_sub],
                [r["n_modes"] for r in rnd_sub],
                alternative="two-sided",
            ),
            "stat_reader_gini_native_gt_random": unpaired_mannwhitney_and_effect(
                [r["reader_gini_mean"] for r in nat_sub],
                [r["reader_gini_mean"] for r in rnd_sub],
                alternative="greater",
            ),
            "stat_narrowing_native_gt_random": unpaired_mannwhitney_and_effect(
                [r["tail_narrowing_delta"] for r in nat_sub],
                [r["tail_narrowing_delta"] for r in rnd_sub],
                alternative="greater",
            ),
        }

    summary = _build_summary(native_rows, rand_rows)
    rand_native_rows = [r for r in native_rows if r["group"] == "rand"]
    top_native_rows = [r for r in native_rows if r["group"] == "top"]
    if rand_native_rows:
        summary["unbiased_rand_subset"] = _build_summary(rand_native_rows, rand_rows)
    if top_native_rows:
        summary["top_selected_subset"] = _build_summary(top_native_rows, rand_rows)

    return {
        "layer": int(target_layer),
        "n_units": n_units,
        "downstream_probe_max_layer": int(max_record_layer),
        "native_units": native_rows,
        "random_units": rand_rows,
        "summary": summary,
    }
