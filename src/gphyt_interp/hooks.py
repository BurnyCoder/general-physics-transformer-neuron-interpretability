"""
PyTorch forward/backward hook and causal intervention engine for GPhyT MLPs.

Global context:
    Directly instruments `PhysicsTransformer.attention_blocks[L]` from
    `FloWsnr/General-Physics-Transformer` (`gphyt/models/transformer/attention.py`):
      - `blk.norm2` -> pre-MLP residual stream `h_att` (input to LayerNorm2)
      - `blk.mlp.mlp[0]` -> Linear up-projection pre-activation `z` (B, T, H, W, d_mlp)
      - `blk.mlp.mlp[1]` -> GELU post-activation `a` (B, T, H, W, d_mlp) [PRIMARY SITE]
      - `blk.mlp.mlp[2]` -> Linear down-projection `W_down a + b_down` (B, T, H, W, d_model)
    Supports zero-overhead recording, Goodfire-style Top-K / percentile-band
    mean-ablation, norm-preserving orthogonal/PCA basis controls, global &
    spatially-localized single-neuron steering, and counterfactual patching.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def get_mlp_modules(model: nn.Module, layer: int) -> Tuple[nn.LayerNorm, nn.Linear, nn.Module, nn.Linear]:
    """Return `(norm2, up_linear, gelu, down_linear)` for GPhyT block `layer`."""
    blk = model.attention_blocks[layer]
    return blk.norm2, blk.mlp.mlp[0], blk.mlp.mlp[1], blk.mlp.mlp[2]


def residual_before_block(model: nn.Module, x: torch.Tensor, layer: int) -> torch.Tensor:
    """Return the exact token stream entering attention block `layer` (no hooks needed).

    Local explanation:
        Mirrors `PhysicsTransformer.differentiate` (third_party/General-Physics-Transformer/
        gphyt/models/transformer/model.py) step by step: optional finite-difference derivative channels,
        tokenizer, optional absolute positional embedding, then blocks `0..layer-1`.
    Global context:
        An intervention at block `layer` cannot change blocks `< layer`, so control sweeps (thousands of
        steered forward passes) cache this prefix once and run only `forward_from_block`.
    """
    h = x
    if model.use_derivatives:
        dt, dh, dw = model.derivatives(x)
        h = torch.cat([x, dt, dh, dw], dim=-1)
    h = model.tokenizer(h)
    if model.init_pos_encodings is not None:
        h = model.init_pos_encodings(h)
    for blk in model.attention_blocks[:layer]:
        h = blk(h)
    return h


def forward_from_block(model: nn.Module, x: torch.Tensor, h: torch.Tensor, layer: int) -> torch.Tensor:
    """Finish a GPhyT forward pass from the cached block-`layer` input `h` (hooks on blocks >= `layer` fire).

    Local explanation:
        Runs blocks `layer..N-1`, the detokenizer, the residual `+ x` and keeps the last frame, exactly
        like `PhysicsTransformer.forward` (`(differentiate(x) + x)[:, -1].unsqueeze(1)`).
    """
    for blk in model.attention_blocks[layer:]:
        h = blk(h)
    out = model.detokenizer(h) + x
    return out[:, -1:]


def random_orthogonal_matrix(dim: int, seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Sample a Haar-distributed random orthogonal matrix `Q` in `O(dim)` via QR with sign correction.

    Local explanation:
        Following Mezzadri (2007), multiplying columns of `Q` by `sign(diag(R))`
        guarantees exact Haar measure over `O(dim)` rather than QR bias.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    if torch.cuda.is_available() and dim >= 512:
        mat_gpu = mat.to("cuda")
        q, r = torch.linalg.qr(mat_gpu)
        signs = torch.sign(torch.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs.unsqueeze(0)
        res = q.to(device=device, dtype=dtype)
        del mat_gpu, q, r, signs
        return res
    q, r = torch.linalg.qr(mat)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs.unsqueeze(0)
    return q.to(device=device, dtype=dtype)


class GPhyTNeuronHookManager:
    """Context-managed hook registry for recording and intervening on GPhyT MLP neurons."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def clear(self) -> None:
        """Remove all currently attached PyTorch hooks cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "GPhyTNeuronHookManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.clear()

    def attach_post_gelu_hook(
        self,
        layer: int,
        fn: Callable[[torch.Tensor], Optional[torch.Tensor]],
    ) -> None:
        """Register a hook transforming or inspecting post-GELU activations `a` at `layer`."""
        _, _, gelu, _ = get_mlp_modules(self.model, layer)

        def _hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> Optional[torch.Tensor]:
            return fn(out)

        self._handles.append(gelu.register_forward_hook(_hook))

    def record_mlp_activations(
        self,
        layers: Sequence[int],
        store_pre_gelu: bool = False,
        to_cpu: bool = True,
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        """Attach recording hooks capturing post-GELU `a` (and optionally pre-GELU `z`)."""
        cache: Dict[str, Dict[int, torch.Tensor]] = {"post": {}, "pre": {}}

        for layer in layers:
            _, up_lin, gelu, _ = get_mlp_modules(self.model, layer)

            def _make_recorder(bucket: str, l_idx: int):
                def _rec(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    t = out.detach()
                    cache[bucket][l_idx] = t.cpu() if to_cpu else t

                return _rec

            self._handles.append(gelu.register_forward_hook(_make_recorder("post", layer)))
            if store_pre_gelu:
                self._handles.append(up_lin.register_forward_hook(_make_recorder("pre", layer)))
        return cache

    def record_residual_writes(self, max_layer: int) -> Dict[str, object]:
        """Record exact additive residual-stream components up to `max_layer` for Taylor attribution.

        Global context:
            In `PhysicsTransformer`, the input `h_att` to `attention_blocks[L].norm2`
            equals `d_tok + sum_{l=0..L} d_att[l] + sum_{l=0..L-1} d_mlp[l]`.
            Capturing each term lets `subcircuits.py` verify exact sum identity
            to `<1e-5` before computing TF-IDF driver/suppressor profiles.
        """
        writes: Dict[str, object] = {
            "tok": None,
            "att": {},
            "mlp_post": {},
            "mlp_out": {},
            "pre_norm2": {},
            "pre_gelu": {},
        }

        # Tokenizer + optional absolute positional encoding write = input to block 0.
        def _capture_tok(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            writes["tok"] = inp[0].detach().float()

        self._handles.append(self.model.attention_blocks[0].register_forward_pre_hook(_capture_tok))

        for l_idx in range(max_layer + 1):
            blk = self.model.attention_blocks[l_idx]

            def _make_att(li: int):
                def _h(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    writes["att"][li] = out.detach().float()

                return _h

            def _make_norm2_pre(li: int):
                def _h(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                    writes["pre_norm2"][li] = inp[0].detach().float()

                return _h

            def _make_mlp_post(li: int):
                def _h(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    writes["mlp_post"][li] = out.detach().float()

                return _h

            def _make_pre_gelu(li: int):
                def _h(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    writes["pre_gelu"][li] = out.detach().float()

                return _h

            def _make_mlp_out(li: int):
                def _h(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    writes["mlp_out"][li] = out.detach().float()

                return _h

            self._handles.append(blk.attention.register_forward_hook(_make_att(l_idx)))
            self._handles.append(blk.norm2.register_forward_pre_hook(_make_norm2_pre(l_idx)))
            self._handles.append(blk.mlp.mlp[0].register_forward_hook(_make_pre_gelu(l_idx)))
            self._handles.append(blk.mlp.mlp[1].register_forward_hook(_make_mlp_post(l_idx)))
            self._handles.append(blk.mlp.register_forward_hook(_make_mlp_out(l_idx)))

        return writes

    def intervene_topk(
        self,
        layer: int,
        k: int,
        baseline: Optional[torch.Tensor] = None,
        complement: bool = False,
        random_mask: bool = False,
        seed: int = 42,
        rank_by_magnitude: bool = False,
    ) -> None:
        """Retain (or ablate, if `complement=True`) Top-K post-GELU activations per token.

        `rank_by_magnitude=True` ranks by raw `|a|` as written in `reports/preregistration.md` H1, while
        still mean-ablating the dropped coordinates; the default ranks by `|a - baseline|` (as implemented
        for every 2026-12-05 result).

        Local explanation:
            Follows Goodfire (`Neurons as an Interpretable Basis`, §2): ranks
            centered activation deviations `|a - baseline|` (or `|a|` when
            `baseline` is None/zero) per token along the last dim `d_mlp`, and
            replaces ablated coordinates with per-neuron Discovery mean `baseline`
            (or zero if `baseline is None`).
        """
        gen = torch.Generator(device="cpu").manual_seed(seed + layer * 997)

        def _fn(a: torch.Tensor) -> torch.Tensor:
            d_mlp = a.shape[-1]
            k_clamped = max(0, min(int(k), d_mlp))
            if k_clamped == d_mlp and not complement:
                return a
            if k_clamped == 0 and complement:
                return a

            base = (
                baseline.to(device=a.device, dtype=a.dtype).view(1, 1, 1, 1, d_mlp)
                if baseline is not None
                else torch.zeros((1, 1, 1, 1, d_mlp), device=a.device, dtype=a.dtype)
            )
            if k_clamped == 0 and not complement:
                return base.expand_as(a).clone()

            if random_mask:
                # Sample independent random-K mask per token using deterministic generator.
                scores = torch.rand(a.shape, generator=gen, dtype=torch.float32).to(a.device)
            else:
                scores = (a - base).abs() if (baseline is not None and not rank_by_magnitude) else a.abs()

            topk_idx = torch.topk(scores, k=k_clamped, dim=-1).indices
            keep_mask = torch.zeros_like(a, dtype=torch.bool)
            keep_mask.scatter_(-1, topk_idx, True)
            if complement:
                keep_mask = ~keep_mask
            return torch.where(keep_mask, a, base.expand_as(a))

        self.attach_post_gelu_hook(layer, _fn)

    def intervene_percentile_band(
        self,
        layer: int,
        low_thresh: torch.Tensor,
        high_thresh: torch.Tensor,
        baseline: Optional[torch.Tensor] = None,
    ) -> None:
        """Mean-ablate weak central percentile band `low_thresh <= a <= high_thresh` (Goodfire §2)."""

        def _fn(a: torch.Tensor) -> torch.Tensor:
            d_mlp = a.shape[-1]
            lo = low_thresh.to(device=a.device, dtype=a.dtype).view(1, 1, 1, 1, d_mlp)
            hi = high_thresh.to(device=a.device, dtype=a.dtype).view(1, 1, 1, 1, d_mlp)
            base = (
                baseline.to(device=a.device, dtype=a.dtype).view(1, 1, 1, 1, d_mlp)
                if baseline is not None
                else torch.zeros((1, 1, 1, 1, d_mlp), device=a.device, dtype=a.dtype)
            )
            in_weak_band = (a >= lo) & (a <= hi)
            return torch.where(in_weak_band, base.expand_as(a), a)

        self.attach_post_gelu_hook(layer, _fn)

    def intervene_rotated_topk(
        self,
        layer: int,
        k: int,
        basis_q: torch.Tensor,
        baseline: Optional[torch.Tensor] = None,
        force_roundtrip: bool = False,
    ) -> None:
        """Apply Top-K sparsification inside an orthogonal basis `Q` (`Q^T Q = I`), then rotate back.

        `force_roundtrip=True` performs the centre -> rotate -> rotate back -> un-centre arithmetic even at K = d_mlp,
        where the default returns the activations untouched. The K = 100 % rotation round-trip floor needs it: with
        the shortcut, that floor is exactly 1 by construction and measures nothing (audit finding, 2026-12-07).

        Global context:
            Critical privileged-basis control (Elhage et al., 2023; Tigges et al.,
            2026): centers `a - baseline`, projects `u = (a - baseline) @ Q`,
            keeps top-K coordinates of `|u|` per token, and reconstructs
            `a' = baseline + u_topk @ Q^T`. Preserves dimension, Euclidean norm,
            and exact centering so any performance gap isolates native-axis privilege.
        """

        def _fn(a: torch.Tensor) -> torch.Tensor:
            d_mlp = a.shape[-1]
            k_clamped = max(0, min(int(k), d_mlp))
            if k_clamped == d_mlp and not force_roundtrip:
                return a
            q = basis_q.to(device=a.device, dtype=a.dtype)
            base = (
                baseline.to(device=a.device, dtype=a.dtype).view(1, 1, 1, 1, d_mlp)
                if baseline is not None
                else torch.zeros((1, 1, 1, 1, d_mlp), device=a.device, dtype=a.dtype)
            )
            centered = a - base
            u = torch.matmul(centered, q)
            topk_idx = torch.topk(u.abs(), k=k_clamped, dim=-1).indices
            keep_mask = torch.zeros_like(u, dtype=torch.bool)
            keep_mask.scatter_(-1, topk_idx, True)
            u_sparse = torch.where(keep_mask, u, torch.zeros_like(u))
            return base + torch.matmul(u_sparse, q.transpose(-1, -2))

        self.attach_post_gelu_hook(layer, _fn)

    def intervene_steer_neurons(
        self,
        layer: int,
        neuron_indices: Sequence[int],
        deltas_or_values: Sequence[float],
        mode: Literal["add", "clamp", "scale"] = "add",
        spatial_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Steer one or more native neurons globally or inside a `(1, T, H, W, 1)` patch mask."""
        idx_list = [int(i) for i in neuron_indices]
        val_list = [float(v) for v in deltas_or_values]
        if len(idx_list) != len(val_list):
            raise ValueError("neuron_indices and deltas_or_values must have identical length")

        def _fn(a: torch.Tensor) -> torch.Tensor:
            out = a.clone()
            mask = (
                spatial_mask.to(device=a.device, dtype=a.dtype)
                if spatial_mask is not None
                else torch.ones((1, 1, 1, 1), device=a.device, dtype=a.dtype)
            )
            # Squeeze trailing dim if caller supplied (1, T, H, W, 1)
            if mask.ndim == 5:
                mask = mask[..., 0]
            for n_idx, val in zip(idx_list, val_list):
                if mode == "add":
                    out[..., n_idx] = out[..., n_idx] + mask * val
                elif mode == "clamp":
                    out[..., n_idx] = torch.where(mask > 0.5, torch.full_like(out[..., n_idx], val), out[..., n_idx])
                elif mode == "scale":
                    out[..., n_idx] = torch.where(mask > 0.5, out[..., n_idx] * val, out[..., n_idx])
                else:
                    raise ValueError(f"Invalid steering mode '{mode}'")
            return out

        self.attach_post_gelu_hook(layer, _fn)

    def intervene_add_direction(
        self,
        layer: int,
        direction: torch.Tensor,
        scale: float,
        spatial_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Add an arbitrary vector `scale * direction` in MLP post-GELU space (for random-direction controls)."""

        def _fn(a: torch.Tensor) -> torch.Tensor:
            vec = (direction.to(device=a.device, dtype=a.dtype) * float(scale)).view(1, 1, 1, 1, -1)
            if spatial_mask is not None:
                m = spatial_mask.to(device=a.device, dtype=a.dtype)
                if m.ndim == 4:
                    m = m.unsqueeze(-1)
                return a + m * vec
            return a + vec

        self.attach_post_gelu_hook(layer, _fn)

    def intervene_patch_neuron(
        self,
        layer: int,
        neuron_idx: int,
        donor_activation: torch.Tensor,
        spatial_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Counterfactual activation patching: replace neuron `neuron_idx` with `donor_activation`."""

        def _fn(a: torch.Tensor) -> torch.Tensor:
            out = a.clone()
            donor = donor_activation.to(device=a.device, dtype=a.dtype)
            if spatial_mask is not None:
                m = spatial_mask.to(device=a.device, dtype=a.dtype)
                if m.ndim == 5:
                    m = m[..., 0]
                out[..., neuron_idx] = torch.where(m > 0.5, donor, out[..., neuron_idx])
            else:
                out[..., neuron_idx] = donor
            return out

        self.attach_post_gelu_hook(layer, _fn)


@contextmanager
def temporary_hooks(model: nn.Module) -> Iterator[GPhyTNeuronHookManager]:
    """Convenience context manager ensuring hooks are always removed even on exceptions."""
    mgr = GPhyTNeuronHookManager(model)
    try:
        yield mgr
    finally:
        mgr.clear()
