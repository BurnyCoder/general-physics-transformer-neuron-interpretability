"""Unit & integration tests for non-expert steering visualization, web packs, plots, and live API."""

from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.glossary import (
    GLOSSARY_CATEGORIES,
    GLOSSARY_ENTRIES,
    export_glossary_json,
    export_glossary_latex,
    export_glossary_markdown,
)
from gphyt_interp.observables import STEERING_TARGET_OBSERVABLES, compute_pixel_observables
from gphyt_interp.steering_plots import plot_layman_steering_guide, plot_readable_steering_card
from gphyt_interp.steering_server import create_steering_lab_app
from gphyt_interp.steering_viz_data import (
    collect_multi_alpha_steering_sweep,
    decode_web_steering_pack,
    export_web_steering_pack,
)
from gphyt_interp.viz_metadata import extract_observable_2d_field


class _TinyBlock(nn.Module):
    """Minimal GPhyT-compatible transformer block exposing `norm2` and `mlp.mlp = [Linear, GELU, Linear]`."""

    def __init__(self, d_model: int = 16, d_mlp: int = 32) -> None:
        super().__init__()
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Linear(d_mlp, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.mlp(self.norm2(x))


class _TinyGPhyT(nn.Module):
    """Lightweight CPU-fast GPhyT surrogate preserving `(B, T, X, Y, 5)` -> `(B, 1, X, Y, 5)` contract."""

    def __init__(self, n_layers: int = 2, d_model: int = 16, d_mlp: int = 32, patch: int = 8) -> None:
        super().__init__()
        self.patch = patch
        self.in_proj = nn.Linear(5 * patch * patch, d_model)
        self.attention_blocks = nn.ModuleList([_TinyBlock(d_model, d_mlp) for _ in range(n_layers)])
        self.out_proj = nn.Linear(d_model, 5 * patch * patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, nx, ny, c = x.shape
        p = self.patch
        hp, wp = nx // p, ny // p
        tok = x.reshape(b, t, hp, p, wp, p, c).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, t, hp, wp, -1)
        h = self.in_proj(tok)
        for blk in self.attention_blocks:
            h = blk(h)
        # Predict next frame from the last time token.
        last_tok = self.out_proj(h[:, -1:])
        out = last_tok.reshape(b, 1, hp, wp, p, p, c).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, 1, nx, ny, c)
        return x[:, -1:] + 0.05 * out


def _make_dummy_window(dataset: str = "rayleigh_benard", nx: int = 32, ny: int = 16, n_out: int = 5) -> TrajectoryWindow:
    torch.manual_seed(7)
    x = torch.randn(4, nx, ny, 5)
    y = x[-1:].repeat(n_out, 1, 1, 1) + 0.1 * torch.randn(n_out, nx, ny, 5)
    return TrajectoryWindow(
        x=x,
        y=y,
        dataset_name=dataset,
        trajectory_id=0,
        time_idx=10,
        dt_stride=1,
        active_channels=(0, 1, 3, 4),
    )


def test_extract_observable_2d_field_matches_compute_pixel_observables_including_temporal_rate() -> None:
    """`extract_observable_2d_field` must match `compute_pixel_observables` and NOT fall back to speed for temporal_rate."""
    torch.manual_seed(0)
    prev = torch.randn(32, 16, 5)
    roll = torch.randn(4, 32, 16, 5)

    # Single-frame exactness across all 11 steering observables.
    ref_single = compute_pixel_observables(roll[0:1][None, ...], prev_frame=prev[None, None, ...])
    for obs in STEERING_TARGET_OBSERVABLES:
        got = extract_observable_2d_field(roll[0].numpy(), obs, prev_frame=prev.numpy())
        expected = ref_single[obs][0, 0].numpy()
        assert np.allclose(got, expected, atol=1e-6), f"Mismatch on single-frame {obs}"

    # Regression test: `temporal_rate` MUST be zero when frame == prev_frame even when speed |u| is huge!
    static_high_speed = prev.clone()
    static_high_speed[..., 3] = 10.0
    static_high_speed[..., 4] = -8.0
    tr_static = extract_observable_2d_field(static_high_speed.numpy(), "temporal_rate", prev_frame=static_high_speed.numpy())
    assert float(tr_static.max()) < 1e-4, "temporal_rate must be ~0 on static frames regardless of speed |u|"

    # Multi-step rollout exactness for temporal_rate using prev_frame for t=0 and frame[t-1] for t>=1.
    tr_roll = extract_observable_2d_field(roll.numpy(), "temporal_rate", prev_frame=prev.numpy())
    assert tr_roll.shape == (4, 32, 16)
    expected_t0 = compute_pixel_observables(roll[0:1][None, ...], prev_frame=prev[None, None, ...])["temporal_rate"][0, 0].numpy()
    expected_t2 = compute_pixel_observables(roll[2:3][None, ...], prev_frame=roll[1:2][None, ...])["temporal_rate"][0, 0].numpy()
    assert np.allclose(tr_roll[0], expected_t0, atol=1e-6)
    assert np.allclose(tr_roll[2], expected_t2, atol=1e-6)


def test_collect_export_decode_web_pack_and_plots_roundtrip(tmp_path: Path) -> None:
    """Full sweep -> NPZ -> gzipped web pack -> decode -> PNG/GIF/layman guide round-trip must succeed cleanly."""
    torch.manual_seed(42)
    model = _TinyGPhyT(n_layers=2, d_model=16, d_mlp=32, patch=8)
    win = _make_dummy_window(nx=32, ny=16, n_out=4)
    lens_stub = np.random.default_rng(1).standard_normal((16, 16, 5)).astype(np.float32)

    alphas = (-4.0, -2.0, 0.0, 2.0, 4.0)
    sweep_paths = []
    for obs in ("vel_y", "temporal_rate"):
        npz_path = tmp_path / f"sweep_L1_N3_{obs}_rayleigh_benard.npz"
        res = collect_multi_alpha_steering_sweep(
            model=model,
            win=win,
            layer=1,
            neuron_idx=3,
            neuron_std=0.5,
            target_observable=obs,
            device=torch.device("cpu"),
            dtype=torch.float32,
            alphas=alphas,
            rollout_steps=4,
            lens_stamp=lens_stub,
            out_npz_path=npz_path,
        )
        assert npz_path.exists()
        assert all(res["meta"]["is_finite"])

        fake_verified = {
            "monotonicity_spearman_rho": 1.0,
            "operating_target_shift": 0.01,
            "operating_specificity_ratio": 3.5,
            "control_specificity_p95": 0.8,
            "localized_patch_energy_frac": 0.72,
            "localized_step3_energy_frac": 0.31,
            "spatial_enrichment": 5.2,
            "vs_random_neurons": {"z_score": 12.4, "m": 100, "p_value": 0.0099, "shapiro_p": 0.42, "control_p95": 0.002},
            "vs_random_directions": {"z_score": 11.1},
            "ood_transfer": {"vs_random_neurons": {"z_score": 6.2}},
            "criteria": {"passes_all_h6": True, "passes_h6_broadcast": True},
            "dose_curve": [
                {"alpha": a, "target_shift_ci": {"mean": 0.005 * a, "ci_low": 0.004 * a, "ci_high": 0.006 * a}}
                for a in (-2.0, 0.0, 2.0)
            ],
        }

        web_dir = tmp_path / "web"
        summary = export_web_steering_pack(
            sweep_npz_path=npz_path,
            verified_neuron_meta=fake_verified,
            out_dir=web_dir,
            vis_xy=(16, 8),
            quiver_xy=(8, 4),
            hist_bins=20,
        )
        json_p = web_dir / f"{summary['pack_id']}.json"
        raw_txt = json_p.read_text(encoding="utf-8")
        assert "NaN" not in raw_txt and "Infinity" not in raw_txt
        decoded = decode_web_steering_pack(json_p)
        meta = decoded["meta"]
        arrs = decoded["arrays"]

        assert arrs["base_obs"].shape == (4, 8, 16)
        assert arrs["steered_delta"].shape == (5, 4, 8, 16)
        assert arrs["ctrl_delta"].shape == (5, 4, 8, 16)
        assert arrs["base_quiver"].shape == (4, 4, 8, 2)
        assert arrs["delta_quiver"].shape == (5, 4, 4, 8, 2)
        assert np.isfinite(arrs["base_obs"]).all()
        if obs == "temporal_rate":
            assert meta["scales"]["has_struct"] is True
            assert "steered_struct" in arrs and "init_struct" in arrs
        else:
            assert meta["scales"]["has_struct"] is False

        # Verify zero-alpha delta is identically 0!
        z_idx = meta["grid"]["zero_alpha_idx"]
        assert int(np.abs(arrs["steered_delta"][z_idx]).max()) == 0

        # Render readable PNG card & sweep GIF cleanly.
        out_png = tmp_path / f"card_{obs}.png"
        out_gif = tmp_path / f"card_{obs}.gif"
        info = plot_readable_steering_card(npz_path, fake_verified, out_png, out_gif, main_variant="XL")
        assert out_png.exists() and out_png.stat().st_size > 10_000
        assert out_gif.exists() and out_gif.stat().st_size > 5_000
        assert info["observable"] == obs
        sweep_paths.append((npz_path, fake_verified))

    guide_png = tmp_path / "fig_steering_guide_layman.png"
    out_g = plot_layman_steering_guide(sweep_paths, guide_png, main_variant="XL")
    assert out_g is not None and guide_png.exists() and guide_png.stat().st_size > 15_000


def test_live_steering_server_endpoints() -> None:
    """FastAPI live steering server must validate inputs and serve global + localized click-patch steering."""
    torch.manual_seed(9)
    model = _TinyGPhyT(n_layers=2, d_model=16, d_mlp=32, patch=8)
    win = _make_dummy_window(nx=32, ny=16, n_out=4)
    app = create_steering_lab_app(
        model=model,
        windows_by_dataset={"rayleigh_benard": win},
        neuron_stds={(1, 3): 0.4},
        device=torch.device("cpu"),
        dtype=torch.float32,
        variant="XL",
        site_dir=None,
        vis_xy=(16, 8),
        quiver_xy=(8, 4),
    )
    client = TestClient(app)

    st = client.get("/api/live_status")
    assert st.status_code == 200
    assert st.json()["online"] is True

    resp = client.post(
        "/api/live_steer",
        json={
            "layer": 1,
            "neuron": 3,
            "observable": "vel_y",
            "dataset": "rayleigh_benard",
            "alpha": 6.5,
            "steps": 3,
            "local_patch": True,
            "patch_xy": [0.35, 0.65],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_finite"] is True
    assert body["patch_box"] is not None
    assert len(body["steered_means"]) == 3
    assert len(body["steered_delta_yx"]) == 3
    assert len(body["steered_delta_yx"][0]) == 8
    assert len(body["steered_delta_yx"][0][0]) == 16


def test_glossary_single_source_of_truth_and_site_tooltip_keys(tmp_path: Path) -> None:
    """Every glossary entry must provide Layman + Expert text, export cleanly, and cover all site `data-term` keys."""
    keys = [e["key"] for e in GLOSSARY_ENTRIES]
    assert len(keys) == len(set(keys)), "Duplicate glossary keys detected"
    key_set = set(keys)

    # All 11 steering observables must be documented in the glossary.
    for obs in STEERING_TARGET_OBSERVABLES:
        assert obs in key_set, f"Missing steering observable '{obs}' from glossary"

    for entry in GLOSSARY_ENTRIES:
        assert entry["category"] in GLOSSARY_CATEGORIES
        assert len(entry["layman"].strip()) >= 20
        assert len(entry["expert"].strip()) >= 20

    # Verify every static `data-term="..."` and `jt("...")` call across `site/` maps to a real glossary key!
    site_dir = Path(__file__).resolve().parents[1] / "site"
    referenced_keys: set[str] = set()
    for fname in ("index.html", "app.js", "steering_lab.js"):
        txt = (site_dir / fname).read_text(encoding="utf-8")
        referenced_keys.update(re.findall(r'data-term="([a-z0-9_]+)"', txt))
        referenced_keys.update(re.findall(r'\bjt\(\s*"([a-z0-9_]+)"', txt))
    assert len(referenced_keys) >= 15
    missing = sorted(referenced_keys - key_set)
    assert not missing, f"Broken site tooltip keys missing from glossary.py: {missing}"

    # Verify JSON, Markdown, and LaTeX exporters produce valid, strict outputs.
    j_path = export_glossary_json(tmp_path / "glossary.json")
    raw_j = j_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_j and "Infinity" not in raw_j
    parsed = json.loads(raw_j)
    assert parsed["n_terms"] == len(GLOSSARY_ENTRIES)

    md_path = export_glossary_markdown(tmp_path / "glossary.md")
    md_txt = md_path.read_text(encoding="utf-8")
    assert "## Physics Quantities" in md_txt and "| **Vorticity" in md_txt

    tex_path = export_glossary_latex(tmp_path / "tab_glossary.tex")
    tex_txt = tex_path.read_text(encoding="utf-8")
    assert "\\begin{longtable}" in tex_txt and "\\end{longtable}" in tex_txt
