"""
Official GPhyT checkpoint downloader, strict model loader, and VRAM fit probe.

Global context:
    Instantiates the exact `PhysicsTransformer` architecture vendored from
    `FloWsnr/General-Physics-Transformer` (Wiesner et al., 2025, arXiv:2509.13805),
    loads pretrained weights from `flwi/Physics-Foundation-Model`, and executes
    the preregistered Run 0 hardware VRAM probe to select the largest model
    scale (`gphyt-XL` target in `bfloat16`) that fits the local 8 GB GPU.
"""

from __future__ import annotations

import gc
import pathlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

# Import config FIRST so `.env` (including HF_HUB_DISABLE_XET / HF_HUB_CACHE) is loaded
# BEFORE `huggingface_hub.constants` reads environment variables at import time!
from gphyt_interp.config import (
    HF_GPHYT_REPO,
    MODEL_VARIANTS,
    InterpConfig,
    ensure_gphyt_on_path,
)
from huggingface_hub import hf_hub_download


def build_gphyt_model_config(
    variant: str,
    img_size: Tuple[int, int, int] = (4, 256, 128),
    patch_size: Tuple[int, int, int] = (1, 16, 16),
) -> Dict[str, Any]:
    """Construct the exact nested config dict expected by `gphyt.models.transformer.model.get_model`.

    Local explanation:
        Mirrors `third_party/General-Physics-Transformer/gphyt/train/train.yml`
        so initialized parameter names and shapes match official Hugging Face
        checkpoints (`flwi/Physics-Foundation-Model`) with `strict=True`.
    """
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown GPhyT variant '{variant}'. Expected one of {list(MODEL_VARIANTS)}")

    return {
        "architecture": "gphyt",
        "img_size": list(img_size),
        "transformer": {
            "input_channels": 5,
            "model_size": MODEL_VARIANTS[variant]["spec"],
            "att_mode": "full",
            "dropout": 0.0,
            "pos_enc_mode": "absolute",
            "patch_size": list(patch_size),
            "stochastic_depth_rate": 0.0,
            "use_derivatives": True,
            "integrator": "Euler",
        },
        "tokenizer": {
            "tokenizer_mode": "linear",
            "detokenizer_mode": "linear",
            "tokenizer_overlap": 0,
            "detokenizer_overlap": 0,
        },
    }


def download_gphyt_checkpoint(variant: str, ckpt_dir: Path) -> Path:
    """Download an official GPhyT `.pth` checkpoint from Hugging Face if not cached locally."""
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown GPhyT variant '{variant}'")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    filename = str(MODEL_VARIANTS[variant]["filename"])
    local_target = ckpt_dir / filename
    if local_target.exists() and local_target.stat().st_size > 1_000_000:
        return local_target
    downloaded = hf_hub_download(
        repo_id=HF_GPHYT_REPO,
        filename=filename,
        local_dir=str(ckpt_dir),
    )
    return Path(downloaded)


def _extract_clean_state_dict(raw_ckpt: Any) -> Dict[str, torch.Tensor]:
    """Extract and sanitize model weights regardless of DDP/compile wrapper prefixes.

    Local explanation:
        Official GPhyT checkpoints may store a top-level `"model_state_dict"`
        dict or a raw `state_dict`, and keys may carry `"module."` or
        `"_orig_mod."` prefixes from DDP / `torch.compile` (`checkpoint_utils.py`).
    """
    if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["model_state_dict"]
    elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
    elif isinstance(raw_ckpt, dict):
        state_dict = raw_ckpt
    else:
        raise TypeError(f"Unexpected checkpoint object type: {type(raw_ckpt)}")

    clean: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k == "_metadata":
            continue
        new_k = k
        for prefix in ("module._orig_mod.", "module.", "_orig_mod."):
            if new_k.startswith(prefix):
                new_k = new_k[len(prefix):]
        clean[new_k] = v
    return clean


def load_gphyt_model(
    variant: str,
    cfg: InterpConfig,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    checkpoint_path: Optional[Path] = None,
    load_weights: bool = True,
) -> nn.Module:
    """Instantiate `PhysicsTransformer` and optionally load official pretrained weights.

    Global context:
        Uses `strict=True` weight loading so any architectural mismatch fails
        loudly immediately instead of silently initializing random layers.
    """
    ensure_gphyt_on_path()
    from gphyt.models.transformer.model import get_model as get_gphyt_model

    model_cfg = build_gphyt_model_config(
        variant=variant,
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
    )
    model = get_gphyt_model(model_cfg)

    if load_weights:
        ckpt_file = checkpoint_path or download_gphyt_checkpoint(variant, cfg.ckpt_dir)
        # Allow PosixPath/WindowsPath globals stored in GPhyT checkpoints on Windows.
        torch.serialization.add_safe_globals([pathlib.PosixPath, pathlib.WindowsPath])
        raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        clean_sd = _extract_clean_state_dict(raw)
        model.load_state_dict(clean_sd, strict=True)
        del raw, clean_sd

    if dtype is not None:
        model = model.to(dtype=dtype)
    if device is not None:
        model = model.to(device=device)
    model.eval()
    return model


def build_tiny_test_model(
    hidden_dim: int = 32,
    mlp_dim: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    img_size: Tuple[int, int, int] = (4, 32, 16),
    patch_size: Tuple[int, int, int] = (1, 16, 16),
) -> nn.Module:
    """Build a tiny randomly initialized `PhysicsTransformer` for fast TDD unit tests.

    Local explanation:
        Preserves the exact `PhysicsTransformer` module hierarchy (including
        `FiniteDifference`, `LinearTokenizer`, `AttentionBlock.norm2`,
        `AttentionBlock.mlp.mlp[0..2]`, and `LinearDetokenizer`) so every hook
        and attribution test validates the true production architecture on CPU.
    """
    ensure_gphyt_on_path()
    from gphyt.models.transformer.model import PhysicsTransformer

    model = PhysicsTransformer(
        num_fields=5,
        hidden_dim=hidden_dim,
        mlp_dim=mlp_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        patch_size=patch_size,
        img_size=img_size,
        use_derivatives=True,
        pos_enc_mode="absolute",
        att_mode="full",
        integrator="Euler",
        tokenizer_mode="linear",
        detokenizer_mode="linear",
        dropout=0.0,
        stochastic_depth_rate=0.0,
    )
    model.eval()
    return model


def probe_variant_vram(
    variant: str,
    cfg: InterpConfig,
    dtype: torch.dtype = torch.bfloat16,
    rollout_steps: int = 25,
) -> Dict[str, Any]:
    """Benchmark peak VRAM across forward+cache, 25-step rollout, and gradient attribution.

    Global context:
        Implements Preregistration §1 (Run 0.1): empirically tests whether
        `gphyt-XL` (or fallback `gphyt-L`, `gphyt-M`, `gphyt-S`) fits inside
        the local RTX 5070 8 GB VRAM budget without OOM.
    """
    result: Dict[str, Any] = {
        "variant": variant,
        "dtype": str(dtype),
        "fits_all": False,
        "forward_cache_gb": None,
        "rollout_25_gb": None,
        "grad_attr_gb": None,
        "num_params": None,
        "error": None,
    }
    if not torch.cuda.is_available():
        result["error"] = "CUDA not available"
        return result

    device = torch.device("cuda:0")
    model = None
    try:
        torch.cuda.init()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
        result["num_params"] = sum(p.numel() for p in model.parameters())

        # 1. Forward pass while caching all MLP post-GELU activations on CPU (as in census).
        x = torch.randn(1, *cfg.img_size, 5, device=device, dtype=dtype)
        cached = []
        handles = []
        for blk in model.attention_blocks:
            handles.append(blk.mlp.mlp[1].register_forward_hook(lambda m, i, o: cached.append(o.detach().cpu())))
        with torch.inference_mode():
            _ = model(x)
        for h in handles:
            h.remove()
        cached.clear()
        torch.cuda.synchronize(device)
        result["forward_cache_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

        # 2. 25-step autoregressive rollout.
        torch.cuda.reset_peak_memory_stats(device)
        x_ar = x.clone()
        with torch.inference_mode():
            for _ in range(rollout_steps):
                y_next = model(x_ar)
                x_ar = torch.cat([x_ar[:, 1:], y_next], dim=1)
        torch.cuda.synchronize(device)
        result["rollout_25_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

        # 3. Gradient attribution backward pass (requires_grad on MLP activations only,
        # freezing model parameter gradients so optimizer/weight-grad VRAM is zero!).
        torch.cuda.reset_peak_memory_stats(device)
        for p in model.parameters():
            p.requires_grad_(False)
        x_grad = torch.randn(1, *cfg.img_size, 5, device=device, dtype=dtype, requires_grad=True)
        # Retain gradients on post-GELU activations across every block.
        acts = []
        handles = []

        def _capture_grad(_m, _inp, out):
            out.retain_grad()
            acts.append(out)

        for blk in model.attention_blocks:
            handles.append(blk.mlp.mlp[1].register_forward_hook(_capture_grad))

        y = model(x_grad)
        # Scalar physical observable proxy (kinetic energy of predicted frame).
        ke = 0.5 * (y[..., 3].float().pow(2) + y[..., 4].float().pow(2)).mean()
        ke.backward()
        for h in handles:
            h.remove()
        grad_ok = all(a.grad is not None for a in acts)
        acts.clear()
        torch.cuda.synchronize(device)
        result["grad_attr_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        max_peak = max(result["forward_cache_gb"], result["rollout_25_gb"], result["grad_attr_gb"])
        result["peak_overall_gb"] = max_peak
        result["fits_all"] = bool(grad_ok and max_peak <= cfg.vram_limit_gb)
    except torch.cuda.OutOfMemoryError as exc:
        result["error"] = f"CUDA OOM: {exc}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
    return result
