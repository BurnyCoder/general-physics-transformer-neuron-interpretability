"""Unit tests for GPhyT MLP hook recording, Top-K/rotated interventions, and steering."""

from __future__ import annotations

import torch

from gphyt_interp.hooks import forward_from_block, random_orthogonal_matrix, residual_before_block, temporary_hooks
from gphyt_interp.model_loader import build_tiny_test_model


def test_identity_hooks_and_full_topk_preserve_output_exact() -> None:
    """Identity recording and Top-K with K=d_mlp must leave model predictions unchanged (<1e-6)."""
    torch.manual_seed(0)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    x = torch.randn(1, 4, 32, 16, 5)
    with torch.inference_mode():
        y_base = model(x)

        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=[0, 1], store_pre_gelu=True, to_cpu=True)
            y_rec = model(x)
        assert torch.allclose(y_base, y_rec, atol=1e-6)
        assert cache["post"][0].shape == (1, 4, 2, 1, 64)
        assert cache["pre"][1].shape == (1, 4, 2, 1, 64)

        with temporary_hooks(model) as hm:
            hm.intervene_topk(layer=0, k=64, baseline=torch.zeros(64))
            y_full_k = model(x)
        assert torch.allclose(y_base, y_full_k, atol=1e-6)


def test_random_orthogonal_matrix_is_exact_and_full_k_rotated_is_identity() -> None:
    """Haar Q must satisfy Q^T Q = I; K=d_mlp preserves output (default shortcut; the real round trip is tested below)."""
    q = random_orthogonal_matrix(64, seed=123, device=torch.device("cpu"))
    err = (q.T @ q - torch.eye(64)).abs().max().item()
    assert err < 1e-5

    torch.manual_seed(1)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    x = torch.randn(1, 4, 32, 16, 5)
    with torch.inference_mode():
        y_base = model(x)
        with temporary_hooks(model) as hm:
            hm.intervene_rotated_topk(layer=1, k=64, basis_q=q, baseline=torch.zeros(64))
            y_rot_full = model(x)
        assert torch.allclose(y_base, y_rot_full, atol=1e-5)

        # Strict sparsity K=8 in native basis must zero out exactly 64-8=56 neurons per token.
        recorded = {}

        def _rec_post(a: torch.Tensor) -> None:
            recorded["a"] = a.detach().clone()

        with temporary_hooks(model) as hm:
            hm.intervene_topk(layer=0, k=8, baseline=None)
            hm.attach_post_gelu_hook(0, _rec_post)
            _ = model(x)
        nnz_per_tok = (recorded["a"] != 0).sum(dim=-1)
        assert torch.all(nnz_per_tok == 8)


def test_localized_steering_and_counterfactual_patching() -> None:
    """Zero-delta steering and self-patching must be exact identities; nonzero steering must perturb output."""
    torch.manual_seed(2)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    x = torch.randn(1, 4, 32, 16, 5)
    with torch.inference_mode():
        with temporary_hooks(model) as hm:
            cache = hm.record_mlp_activations(layers=[1], to_cpu=True)
            y_base = model(x)
        donor_self = cache["post"][1][..., 7]

        # Self-patching neuron 7 with its own activation must be an exact identity.
        with temporary_hooks(model) as hm:
            hm.intervene_patch_neuron(layer=1, neuron_idx=7, donor_activation=donor_self)
            y_self = model(x)
        assert torch.allclose(y_base, y_self, atol=1e-6)

        # Positive steering must measurably change output.
        mask = torch.zeros(1, 4, 2, 1, 1)
        mask[:, :, 0, 0, :] = 1.0
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(layer=1, neuron_indices=[7], deltas_or_values=[5.0], mode="add", spatial_mask=mask)
            y_steered = model(x)
        assert (y_steered - y_base).abs().max().item() > 1e-4


def test_prefix_cached_forward_matches_full_forward_with_and_without_steering() -> None:
    """`residual_before_block` + `forward_from_block` must equal `model(x)` exactly, also under a hook."""
    torch.manual_seed(3)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=3, img_size=(4, 32, 16))
    x = torch.randn(2, 4, 32, 16, 5)
    with torch.inference_mode():
        for layer in (0, 1, 2):
            h = residual_before_block(model, x, layer)
            assert torch.allclose(forward_from_block(model, x, h, layer), model(x), atol=1e-6)
            with temporary_hooks(model) as hm:
                hm.intervene_steer_neurons(layer, [5], [3.0], mode="add")
                y_full = model(x)
                y_pref = forward_from_block(model, x, h, layer)
            assert torch.allclose(y_full, y_pref, atol=1e-6)
            assert not torch.allclose(y_full, model(x), atol=1e-6)


def test_full_k_rotated_round_trip_only_runs_when_forced() -> None:
    """At K = d_mlp the default hook is a no-op; force_roundtrip=True must actually apply (a - b) Q Q^T + b.

    A non-orthogonal "basis" (2 I, so Q Q^T = 4 I) makes the difference visible: the forced round trip scales the
    centred activations by 4 and changes the output, while the default shortcut leaves the output untouched. This is
    the bug that made the first clean run's K = 100 % round-trip floor exactly 1 (audit, 2026-12-07).
    """
    torch.manual_seed(2)
    model = build_tiny_test_model(hidden_dim=32, mlp_dim=64, num_heads=4, num_layers=2, img_size=(4, 32, 16))
    x = torch.randn(1, 4, 32, 16, 5)
    q_bad = 2.0 * torch.eye(64)
    q_haar = random_orthogonal_matrix(64, seed=7, device=torch.device("cpu"))
    with torch.inference_mode():
        y_base = model(x)
        with temporary_hooks(model) as hm:
            hm.intervene_rotated_topk(layer=1, k=64, basis_q=q_bad, baseline=torch.zeros(64))
            y_default = model(x)
        with temporary_hooks(model) as hm:
            hm.intervene_rotated_topk(layer=1, k=64, basis_q=q_bad, baseline=torch.zeros(64), force_roundtrip=True)
            y_forced_bad = model(x)
        with temporary_hooks(model) as hm:
            hm.intervene_rotated_topk(layer=1, k=64, basis_q=q_haar, baseline=torch.full((64,), 0.1), force_roundtrip=True)
            y_forced_haar = model(x)
    assert torch.equal(y_base, y_default)  # shortcut: nothing computed
    assert not torch.allclose(y_base, y_forced_bad, atol=1e-3)  # the round trip really ran
    assert torch.allclose(y_base, y_forced_haar, atol=1e-4)  # an orthogonal round trip is the identity up to rounding
