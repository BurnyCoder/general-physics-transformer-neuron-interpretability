"""
Confirmatory H6 replication of the seven headline steering neurons on fresh trajectories.

Global context:
    Implements `reports/preregistration-addendum-2026-12-06.md` §2 exactly:
      * fresh Well test files never loaded by the original study (`file_set="replication"`),
        one midpoint window per trajectory;
      * every preregistered H6 criterion (C1-C5) evaluated LITERALLY, with control banks large enough
        that the preregistered Holm thresholds are attainable where the layer width allows it
        (complete enumeration of all 5,119 other neurons of the layer; 7,500 random directions;
        1,000 patching / ablation controls);
      * exact prefix caching (an intervention at block L cannot change blocks < L), Besag & Clifford
        (1991) futility stopping, and per-chunk checkpoints so a multi-hour run resumes after a reboot.
    The pure-NumPy decision functions (`summarize_unit`, `apply_family_holm`) are separated from the
    GPU measurement code so `tests/test_h6_replication.py` can check them on synthetic draws.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from gphyt_interp.data_loader import TrajectoryWindow
from gphyt_interp.hooks import forward_from_block, get_mlp_modules, residual_before_block, temporary_hooks
from gphyt_interp.observables import STEERING_TARGET_OBSERVABLES, compute_global_observable_scalars
from gphyt_interp.stats import exact_spearman, holm_bonferroni
from gphyt_interp.steering import _batch_forward_observables

# ---- Pre-specified constants (addendum §2.2-§2.4); changing any of them breaks the preregistration ----
REPLICATION_UNITS: Tuple[Tuple[int, int, str], ...] = (
    (31, 213, "vel_y"),
    (31, 445, "vel_x"),
    (26, 3317, "vel_x"),
    (26, 886, "vorticity"),
    (26, 3787, "vorticity"),
    (9, 4765, "temporal_rate"),
    (9, 1899, "temporal_rate"),
)
CONTROL_SEED = 20261206
N_DIRECTIONS = 7_500
N_C5_CONTROLS = 1_000
FUTILITY_MIN_DRAWS = 1_000
FUTILITY_H = 10
CHUNK = 250
OPERATING_ALPHA = 2.0
DOSE_ALPHAS: Tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
ROLLOUT_STEPS = 10
OBS = list(STEERING_TARGET_OBSERVABLES)


# =====================================================================================================
# Pure decision logic (no GPU) — unit tested
# =====================================================================================================
def permutation_p(target_stat: float, control_stats: np.ndarray, two_sided: bool = True) -> Dict[str, float]:
    """Phipson & Smyth (2010) p = (1 + #exceedances) / (N + 1) plus the exceedance count."""
    c = np.asarray(control_stats, dtype=np.float64)
    exc = int(np.sum(np.abs(c) >= abs(target_stat))) if two_sided else int(np.sum(c >= target_stat))
    return {"p": float((exc + 1) / (len(c) + 1)), "exceedances": exc, "n": int(len(c))}


def glass_delta(target_stat: float, control_stats: np.ndarray) -> float:
    """Standardized distance of |target| from the |control| distribution (Glass's Delta, n_target = 1)."""
    a = np.abs(np.asarray(control_stats, dtype=np.float64))
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float((abs(target_stat) - a.mean()) / sd) if sd > 1e-15 else float("inf")


def wilcoxon_vs_control_quantile(target_traj: np.ndarray, control_traj: np.ndarray, q: float = 0.95) -> Dict[str, float]:
    """Exact one-sided Wilcoxon signed-rank of |target_t| - quantile_q_c(|control_{c,t}|) over trajectories.

    Local explanation:
        `control_traj` has shape (n_controls, n_traj). For every trajectory the target must beat the
        q-quantile of the control magnitudes; the signed-rank test asks whether it does so consistently.
    """
    tq = np.quantile(np.abs(control_traj), q, axis=0)
    diff = np.abs(np.asarray(target_traj, dtype=np.float64)) - tq
    if np.all(np.abs(diff) < 1e-15):
        return {"p": 1.0, "n_traj": int(len(diff)), "n_positive": 0}
    res = stats.wilcoxon(diff, alternative="greater", method="exact")
    return {"p": float(res.pvalue), "n_traj": int(len(diff)), "n_positive": int(np.sum(diff > 0))}


def specificity(shift_mean: float, collateral_mean: float, rms: float) -> float:
    """RMS-normalized target shift divided by mean RMS-normalized collateral shift (original C3 metric)."""
    return float((abs(shift_mean) / rms) / (collateral_mean + 1e-6))


def summarize_unit(core: Dict[str, Any], arms: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """Compute raw (pre-Holm) statistics for one unit from its target measurements and control banks.

    Args:
        core: target-side measurements written by `measure_unit_core` (+ C5 target statistics).
        arms: {"neurons" | "directions": {"shifts": (N, T), "collat": (N, T)},
               "ablation": {"stat": (m,)}, "patch": {"stat": (m,)}} with per-control arrays.
    """
    s_traj = np.asarray(core["op_shift_traj"], dtype=np.float64)
    s_stat = float(s_traj.mean())
    rms = float(core["target_rms"])
    out: Dict[str, Any] = {"S_target": s_stat}

    # C2 arms: permutation p, Wilcoxon-vs-q95 p, Glass's Delta; C3 control specificities.
    ctrl_specs: List[float] = []
    for arm in ("neurons", "directions"):
        sh = np.asarray(arms[arm]["shifts"], dtype=np.float64)
        co = np.asarray(arms[arm]["collat"], dtype=np.float64)
        c_stats = sh.mean(axis=1)
        perm = permutation_p(s_stat, c_stats, two_sided=True)
        if arms[arm].get("stopped_early"):
            # Besag & Clifford (1991) sequential p = h / l at the stopping time (decision-irrelevant: futile arm).
            perm["p_besag_clifford"] = float(perm["exceedances"] / max(perm["n"], 1))
        out[arm] = {
            **perm,
            "stopped_early": bool(arms[arm].get("stopped_early", False)),
            "wilcoxon_q95": wilcoxon_vs_control_quantile(s_traj, sh, 0.95),
            "glass_delta": glass_delta(s_stat, c_stats),
            "control_abs_mean": float(np.abs(c_stats).mean()),
            "control_abs_p95": float(np.quantile(np.abs(c_stats), 0.95)),
            "control_abs_max": float(np.abs(c_stats).max()),
        }
        ctrl_specs.extend(specificity(m, c, rms) for m, c in zip(c_stats, co.mean(axis=1)))

    # C1: exact Spearman on the 7-point dose curve.
    sp = exact_spearman(core["dose_alphas"], core["dose_shift_means"], alternative="two-sided")
    out["c1"] = {**sp, "pass": bool(abs(sp["rho"]) >= 0.85 and sp["p_exact"] < 0.01)}

    # C3: specificity vs the 95th percentile of all control specificities + rollout stability.
    t_spec = specificity(s_stat, float(np.mean(core["op_collat_traj"])), rms)
    p95 = float(np.quantile(ctrl_specs, 0.95))
    roll = core["rollout"]
    roll_ok = bool(roll["all_finite"] and roll["max_abs_ratio"] <= 10.0 and 0.1 <= roll["ke_ratio_min"] and roll["ke_ratio_max"] <= 10.0 and roll["div_ratio_max"] <= 10.0)
    out["c3"] = {"target_specificity": t_spec, "control_specificity_p95": p95, "rollout_ok": roll_ok, "pass": bool(t_spec > p95 and roll_ok)}

    # C4: strict > 0.60, flagged trivial for the final layer.
    loc = float(core["locality_mean"])
    out["c4"] = {"locality_mean": loc, "architecturally_trivial": bool(core["is_final_layer"]), "pass": bool(loc > 0.60)}

    # C5 arms (one-sided): ablation shift signed by the predicted direction, patch shift (> 0 expected).
    abl_t = float(core["ablation_signed_shift"])
    abl_c = np.asarray(arms["ablation"]["stat"], dtype=np.float64)
    pat_t = float(core["patch_shift"])
    pat_c = np.asarray(arms["patch"]["stat"], dtype=np.float64)
    out["c5_ablation"] = {**permutation_p(abl_t, abl_c, two_sided=False), "signed_shift": abl_t, "directional": bool(abl_t > 0.0)}
    out["c5_patch"] = {**permutation_p(pat_t, pat_c, two_sided=False), "shift": pat_t}
    return out


def apply_family_holm(units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Holm-adjust each arm across the 7-unit family and write literal / strict verdicts (addendum §2.3)."""
    def _adj(get: Callable[[Dict[str, Any]], float]) -> List[float]:
        return holm_bonferroni([get(u) for u in units])

    adj = {
        "neur_perm": _adj(lambda u: u["neurons"]["p"]),
        "dir_perm": _adj(lambda u: u["directions"]["p"]),
        "neur_wil": _adj(lambda u: u["neurons"]["wilcoxon_q95"]["p"]),
        "dir_wil": _adj(lambda u: u["directions"]["wilcoxon_q95"]["p"]),
        "abl": _adj(lambda u: u["c5_ablation"]["p"]),
        "patch": _adj(lambda u: u["c5_patch"]["p"]),
    }
    out = []
    for i, u in enumerate(units):
        u = dict(u)
        for k, v in adj.items():
            u[f"p_adj_{k}"] = float(v[i])
        arm_ok = {}
        for arm, key in (("neurons", "neur"), ("directions", "dir")):
            sig = u[f"p_adj_{key}_perm"] < 0.001 or u[f"p_adj_{key}_wil"] < 0.001
            arm_ok[arm] = bool(sig and u[arm]["glass_delta"] > 1.5)
        c2 = bool(arm_ok["neurons"] and arm_ok["directions"])
        c2_strict = bool(c2 and u["p_adj_neur_perm"] < 0.001 and u["p_adj_dir_perm"] < 0.001)
        c5 = bool(u["c5_ablation"]["directional"] or u["p_adj_patch"] < 0.01)
        c5_strict = bool(u["p_adj_abl"] < 0.01 or u["p_adj_patch"] < 0.01)
        lit = bool(u["c1"]["pass"] and c2 and u["c3"]["pass"] and u["c4"]["pass"] and c5)
        u["c2"] = {"pass": c2, "pass_strict_perm": c2_strict, "arms": arm_ok}
        u["c5"] = {"pass": c5, "pass_strict": c5_strict}
        u["replicates_literal"] = lit
        u["replicates_strict"] = bool(lit and c2_strict and c5_strict)
        out.append(u)
    return out


def family_verdict(units: List[Dict[str, Any]]) -> Dict[str, Any]:
    """H6-on-fresh-data verdict: confirmed iff >=1 literal replication with non-trivial locality."""
    lit = [u for u in units if u["replicates_literal"]]
    nontrivial = [u for u in lit if not u["c4"]["architecturally_trivial"]]
    if nontrivial:
        verdict = "confirmed"
    elif lit:
        verdict = "confirmed_trivial_locality_only"
    else:
        verdict = "falsified"
    return {"verdict": verdict, "n_replicating_literal": len(lit), "n_replicating_strict": sum(u["replicates_strict"] for u in units)}


# =====================================================================================================
# GPU measurement code
# =====================================================================================================
@dataclass
class UnitContext:
    """Everything one unit's control sweeps need, cached once on the GPU."""

    model: nn.Module
    x: torch.Tensor  # (W, 4, H, W, 5) on device
    h: torch.Tensor  # prefix residual entering block `layer`, (W, ...) on device
    base_obs: np.ndarray  # (n_obs, W)
    rms: np.ndarray  # (n_obs,)
    layer: int
    neuron: int
    target_idx: int
    sigma: float
    mean: float
    target_res_norm: float
    w_down: torch.Tensor  # (d_model, d_mlp) float32 on CPU
    batch: int


def _capture_into(store: List[torch.Tensor], select: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], None]:
    """Build a post-GELU hook that appends `select(a)` to `store` and leaves the activation unchanged."""

    def _fn(a: torch.Tensor) -> None:
        store.append(select(a))
        return None

    return _fn


def _obs_matrix(y: torch.Tensor, x_last: torch.Tensor) -> np.ndarray:
    """Return all 11 global observables as a float64 array of shape (n_obs, B)."""
    sc = compute_global_observable_scalars(y, last_input_frame=x_last)
    return np.stack([sc[k].detach().float().cpu().numpy().astype(np.float64) for k in OBS], axis=0)


def _suffix_obs(ctx: UnitContext, idx: Optional[Sequence[int]] = None) -> np.ndarray:
    """Run the cached suffix forward (under whatever hooks are active) on window subset `idx`."""
    sel = list(range(ctx.x.shape[0])) if idx is None else list(idx)
    outs = []
    for i in range(0, len(sel), ctx.batch):
        j = sel[i : i + ctx.batch]
        xb, hb = ctx.x[j], ctx.h[j]
        outs.append(_obs_matrix(forward_from_block(ctx.model, xb, hb, ctx.layer), xb[:, -1:]))
    return np.concatenate(outs, axis=1)


def _shift_and_collateral(ctx: UnitContext, obs: np.ndarray, idx: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-window target shift and mean RMS-normalized collateral shift vs the cached baseline."""
    base = ctx.base_obs if idx is None else ctx.base_obs[:, list(idx)]
    d = obs - base
    shift = d[ctx.target_idx]
    others = [k for k in range(len(OBS)) if k != ctx.target_idx]
    collat = (np.abs(d[others]) / ctx.rms[others, None]).mean(axis=0)
    return shift, collat


def _eval_add_neuron(ctx: UnitContext, n: int, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    with temporary_hooks(ctx.model) as hm:
        hm.intervene_steer_neurons(ctx.layer, [int(n)], [float(delta)], mode="add")
        obs = _suffix_obs(ctx)
    return _shift_and_collateral(ctx, obs)


def _direction(layer: int, j: int, d_mlp: int) -> torch.Tensor:
    """Deterministic unit Gaussian direction #j of layer `layer` (seeded per index -> resumable)."""
    r = np.random.default_rng([CONTROL_SEED, layer, j]).standard_normal(d_mlp).astype(np.float32)
    v = torch.from_numpy(r)
    return v / (v.norm() + 1e-12)


def neuron_control_order(layer: int, target: int, d_mlp: int) -> List[int]:
    """Pre-specified random enumeration order of all other neurons of `layer` (seed CONTROL_SEED)."""
    perm = np.random.default_rng([CONTROL_SEED, layer]).permutation(d_mlp)
    return [int(i) for i in perm if int(i) != int(target)]


def _save_npz(path: Path, **arrays: Any) -> None:
    """Atomic npz write (tmp file + replace) so an interrupted run never leaves a corrupt checkpoint."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    # On Windows os.replace raises PermissionError (WinError 5) while another process (indexer, antivirus,
    # a reader) briefly holds the target open; retry with backoff instead of killing a multi-hour run.
    # https://docs.python.org/3/library/os.html#os.replace
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.5 * (attempt + 1))
    tmp.replace(path)


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    """Load every array eagerly and CLOSE the file: a lazily-open NpzFile blocks a later os.replace on Windows."""
    with np.load(path) as z:  # NpzFile is a context manager: https://numpy.org/doc/stable/reference/generated/numpy.lib.npyio.NpzFile.html
        return {k: z[k] for k in z.files}


def run_c2_arm(ctx: UnitContext, arm: str, out_path: Path, logger: Any, live: Any = None) -> Dict[str, Any]:
    """Run (or resume) one C2 control bank with chunked checkpoints and Besag-Clifford futility stopping."""
    d_mlp = ctx.w_down.shape[1]
    ids = neuron_control_order(ctx.layer, ctx.neuron, d_mlp) if arm == "neurons" else list(range(N_DIRECTIONS))
    shifts: List[np.ndarray] = []
    collat: List[np.ndarray] = []
    if out_path.exists():
        z = _load_npz(out_path)
        shifts, collat = list(z["shifts"]), list(z["collat"])
        if bool(z["complete"]) or bool(z["stopped_early"]):
            return {"shifts": z["shifts"], "collat": z["collat"], "stopped_early": bool(z["stopped_early"]), "ids": z["ids"]}
    s_target = abs(float(np.mean(ctx_target_shift(ctx))))
    t0 = time.time()
    n_start = len(shifts)
    stopped = False
    for i in range(n_start, len(ids)):
        cid = ids[i]
        if arm == "neurons":
            col = float(ctx.w_down[:, cid].norm().item()) + 1e-12
            sh, co = _eval_add_neuron(ctx, cid, ctx.target_res_norm / col)
        else:
            v = _direction(ctx.layer, cid, d_mlp)
            scale = ctx.target_res_norm / (float(torch.matmul(ctx.w_down, v).norm().item()) + 1e-12)
            with temporary_hooks(ctx.model) as hm:
                hm.intervene_add_direction(ctx.layer, v, scale=scale)
                obs = _suffix_obs(ctx)
            sh, co = _shift_and_collateral(ctx, obs)
        shifts.append(sh.astype(np.float32))
        collat.append(co.astype(np.float32))
        n_done = i + 1
        if n_done % CHUNK == 0 or n_done == len(ids):
            exc = int(np.sum(np.abs(np.mean(np.asarray(shifts, dtype=np.float64), axis=1)) >= s_target))
            stopped = bool(n_done >= FUTILITY_MIN_DRAWS and exc >= FUTILITY_H and n_done < len(ids))
            _save_npz(out_path, ids=np.asarray(ids[:n_done]), shifts=np.asarray(shifts), collat=np.asarray(collat),
                      complete=np.asarray(n_done == len(ids)), stopped_early=np.asarray(stopped))
            rate = (n_done - n_start) / max(time.time() - t0, 1e-6)
            logger.info("    L%d N%d %-10s %5d/%d controls | exceedances=%d | %.1f ctrl/s | ETA %.1f min%s",
                        ctx.layer, ctx.neuron, arm, n_done, len(ids), exc, rate, (len(ids) - n_done) / max(rate, 1e-6) / 60,
                        " | FUTILITY STOP" if stopped else "")
            if live is not None:
                live.emit("run5_h6_replicate", n_done, {"unit": f"L{ctx.layer}N{ctx.neuron}", "arm": arm, "exceedances": exc, "total": len(ids)})
            if stopped:
                break
    return {"shifts": np.asarray(shifts), "collat": np.asarray(collat), "stopped_early": stopped, "ids": np.asarray(ids[: len(shifts)])}


def ctx_target_shift(ctx: UnitContext) -> np.ndarray:
    """Per-window target shift at the operating point alpha = +2 sigma (cached on the context)."""
    cached = getattr(ctx, "_op_shift", None)
    if cached is None:
        sh, co = _eval_add_neuron(ctx, ctx.neuron, OPERATING_ALPHA * ctx.sigma)
        ctx._op_shift, ctx._op_collat = sh, co  # type: ignore[attr-defined]
        cached = sh
    return cached


@torch.inference_mode()
def measure_unit_core(ctx: UnitContext, windows: Sequence[TrajectoryWindow], device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    """Target-side measurements: C1 dose curve, operating shift, C3 rollouts, C4 locality, C5 target shifts."""
    model, L, n = ctx.model, ctx.layer, ctx.neuron
    num_layers = len(model.attention_blocks)

    # C1 dose-response (per-window shift; one window per trajectory -> trajectory-level).
    dose_means: List[float] = []
    for a in DOSE_ALPHAS:
        if abs(a) < 1e-12:
            dose_means.append(0.0)
            continue
        sh, _ = _eval_add_neuron(ctx, n, a * ctx.sigma)
        dose_means.append(float(sh.mean()))
    op_shift = ctx_target_shift(ctx)
    op_collat = ctx._op_collat  # type: ignore[attr-defined]

    # C3 rollouts from ALL windows at alpha in {0, +2, -2} sigma (full forward; steering on every step).
    def _rollout(alpha: float) -> Dict[str, np.ndarray]:
        x_ar = ctx.x.clone()
        max_abs = np.zeros(x_ar.shape[0])
        finite = True
        last = None
        with temporary_hooks(model) as hm:
            if abs(alpha) > 1e-12:
                hm.intervene_steer_neurons(L, [n], [alpha * ctx.sigma], mode="add")
            for _ in range(ROLLOUT_STEPS):
                ys = torch.cat([model(x_ar[i : i + ctx.batch]) for i in range(0, x_ar.shape[0], ctx.batch)], dim=0)
                finite = finite and bool(torch.isfinite(ys).all().item())
                max_abs = np.maximum(max_abs, ys.detach().float().abs().amax(dim=(1, 2, 3, 4)).cpu().numpy())
                last = _obs_matrix(ys, x_ar[:, -1:])
                x_ar = torch.cat([x_ar[:, 1:], ys], dim=1)
        return {"max_abs": max_abs, "finite": np.asarray(finite), "last": last}

    r0, rp, rn = _rollout(0.0), _rollout(OPERATING_ALPHA), _rollout(-OPERATING_ALPHA)
    ke, dv = OBS.index("kinetic_energy"), OBS.index("abs_divergence")
    ke_ratios = [float(r["last"][ke].mean() / max(r0["last"][ke].mean(), 1e-12)) for r in (rp, rn)]
    dv_ratios = [float(r["last"][dv].mean() / max(r0["last"][dv].mean(), 1e-12)) for r in (rp, rn)]
    max_ratio = float(max((r["max_abs"] / np.maximum(r0["max_abs"], 1.0)).max() for r in (rp, rn)))
    rollout = {
        "all_finite": bool(r0["finite"] and rp["finite"] and rn["finite"]),
        "max_abs_ratio": max_ratio,
        "ke_ratio_min": min(ke_ratios), "ke_ratio_max": max(ke_ratios),
        "div_ratio_max": max(dv_ratios),
        "ke_ratios_pos_neg": ke_ratios, "div_ratios_pos_neg": dv_ratios,
        "target_step10_base_pos_neg": [float(r["last"][ctx.target_idx].mean()) for r in (r0, rp, rn)],
    }

    # C4 locality on ALL windows: central 2x2 token patch + 1-patch halo, active channels only.
    shape_probe: List[torch.Tensor] = []
    with temporary_hooks(model) as hm:
        hm.attach_post_gelu_hook(L, _capture_into(shape_probe, lambda a: a[..., n].detach()))
        _ = forward_from_block(model, ctx.x[:1], ctx.h[:1], L)
    _, tp, hp, wp = shape_probe[0].shape
    H, Wd = ctx.x.shape[2], ctx.x.shape[3]
    ph, pw = H // hp, Wd // wp
    cy, cx = hp // 2, wp // 2
    y_lo, y_hi, x_lo, x_hi = max(0, cy - 1), min(hp, cy + 1), max(0, cx - 1), min(wp, cx + 1)
    mask = torch.zeros((1, tp, hp, wp, 1), dtype=torch.float32)
    mask[:, :, y_lo:y_hi, x_lo:x_hi, :] = 1.0
    py0, py1 = max(0, (y_lo - 1) * ph), min(H, (y_hi + 1) * ph)
    px0, px1 = max(0, (x_lo - 1) * pw), min(Wd, (x_hi + 1) * pw)
    halo_area = float((py1 - py0) * (px1 - px0) / float(H * Wd))
    loc1, loc3 = [], []
    for wi, w in enumerate(windows):
        ch = list(w.active_channels)
        x1 = ctx.x[wi : wi + 1]
        yb = model(x1).float()
        with temporary_hooks(model) as hm:
            hm.intervene_steer_neurons(L, [n], [OPERATING_ALPHA * ctx.sigma], mode="add", spatial_mask=mask)
            yl = model(x1).float()
        e = (yl[..., ch] - yb[..., ch]).pow(2).sum(dim=-1)[0, 0]
        loc1.append(float(e[py0:py1, px0:px1].sum().item() / (e.sum().item() + 1e-12)))
        xb_ar, xl_ar = x1.clone(), torch.cat([x1[:, 1:], yl.to(dtype)], dim=1)
        xb_ar = torch.cat([xb_ar[:, 1:], yb.to(dtype)], dim=1)
        for _ in range(2):
            yb2, yl2 = model(xb_ar), model(xl_ar)
            xb_ar, xl_ar = torch.cat([xb_ar[:, 1:], yb2], dim=1), torch.cat([xl_ar[:, 1:], yl2], dim=1)
        e3 = (yl2.float()[..., ch] - yb2.float()[..., ch]).pow(2).sum(dim=-1)[0, 0]
        loc3.append(float(e3[py0:py1, px0:px1].sum().item() / (e3.sum().item() + 1e-12)))

    # C5 target: natural activation per window, ablation on top-50% firing windows, 6 same-dataset patch pairs.
    acts: List[torch.Tensor] = []
    with temporary_hooks(model) as hm:
        hm.attach_post_gelu_hook(L, _capture_into(acts, lambda a: a[..., n].detach().float().cpu()))
        _ = _suffix_obs(ctx)
    act = torch.cat(acts, dim=0)  # (W, tp, hp, wp)
    strength = act.abs().mean(dim=(1, 2, 3)).numpy()
    signed = act.mean(dim=(1, 2, 3)).numpy()
    top = [int(i) for i in np.argsort(strength)[::-1][: max(1, len(windows) // 2)]]
    nat_top = float(signed[top].mean())
    s_op = float(op_shift.mean())
    pred = float(np.sign((ctx.mean - nat_top) * s_op)) or (float(-np.sign(s_op)) if s_op else 1.0)
    with temporary_hooks(model) as hm:
        hm.intervene_steer_neurons(L, [n], [ctx.mean], mode="clamp")
        abl_obs = _suffix_obs(ctx, top)
    abl_shift, _ = _shift_and_collateral(ctx, abl_obs, top)
    pairs = patch_pairs(windows, ctx.base_obs[ctx.target_idx])
    donors, recips = [p[0] for p in pairs], [p[1] for p in pairs]
    pat_shift = patch_shift_for_neuron(ctx, n, donors, recips)

    return {
        "layer": L, "neuron": n, "is_final_layer": bool(L == num_layers - 1),
        "sigma": ctx.sigma, "neuron_mean": ctx.mean, "target_res_norm": ctx.target_res_norm,
        "target_rms": float(ctx.rms[ctx.target_idx]),
        "dose_alphas": list(DOSE_ALPHAS), "dose_shift_means": dose_means,
        "op_shift_traj": op_shift.tolist(), "op_collat_traj": op_collat.tolist(),
        "rollout": rollout,
        "locality_per_window": loc1, "locality_mean": float(np.mean(loc1)),
        "locality_step3_per_window": loc3, "locality_step3_mean": float(np.mean(loc3)),
        "halo_area_frac": halo_area, "spatial_enrichment": float(np.mean(loc1) / max(halo_area, 1e-6)),
        "ablation_windows": top, "ablation_pred_sign": pred,
        "ablation_shift_per_window": abl_shift.tolist(), "ablation_signed_shift": float(abl_shift.mean() * pred),
        "patch_pairs": pairs, "patch_shift": pat_shift,
    }


def patch_pairs(windows: Sequence[TrajectoryWindow], target_vals: np.ndarray, k: int = 3) -> List[Tuple[int, int]]:
    """Within each dataset pair the k highest-Phi windows (donors) with the k lowest (recipients)."""
    by_ds: Dict[str, List[int]] = {}
    for i, w in enumerate(windows):
        by_ds.setdefault(w.dataset_name, []).append(i)
    pairs: List[Tuple[int, int]] = []
    for ds in sorted(by_ds):
        idx = sorted(by_ds[ds], key=lambda i: float(target_vals[i]))
        kk = min(k, len(idx) // 2)
        lows, highs = idx[:kk], idx[::-1][:kk]
        pairs.extend((int(h), int(lo)) for h, lo in zip(highs, lows))
    return pairs


def patch_shift_for_neuron(ctx: UnitContext, neuron: int, donors: Sequence[int], recips: Sequence[int],
                           donor_acts: Optional[torch.Tensor] = None) -> float:
    """Mean target shift when neuron `neuron`'s donor activation is transplanted into each recipient."""
    if donor_acts is None:
        donor_acts = record_donor_acts(ctx, donors)
    with temporary_hooks(ctx.model) as hm:
        hm.intervene_patch_neuron(ctx.layer, int(neuron), donor_acts[..., int(neuron)])
        obs = _obs_matrix(forward_from_block(ctx.model, ctx.x[list(recips)], ctx.h[list(recips)], ctx.layer), ctx.x[list(recips)][:, -1:])
    sh, _ = _shift_and_collateral(ctx, obs, recips)
    return float(sh.mean())


def record_donor_acts(ctx: UnitContext, donors: Sequence[int]) -> torch.Tensor:
    """Record the full post-GELU activation tensor of block `layer` on the donor windows (kept on device)."""
    cap: List[torch.Tensor] = []
    with temporary_hooks(ctx.model) as hm:
        hm.attach_post_gelu_hook(ctx.layer, _capture_into(cap, lambda a: a.detach().clone()))
        _ = forward_from_block(ctx.model, ctx.x[list(donors)], ctx.h[list(donors)], ctx.layer)
    return cap[0]


@torch.inference_mode()
def run_c5_arms(ctx: UnitContext, core: Dict[str, Any], layer_means: np.ndarray, out_path: Path, logger: Any) -> Dict[str, Dict[str, np.ndarray]]:
    """C5 control banks: m=1,000 random neurons clamped to their Discovery means / patched donor->recipient."""
    if out_path.exists():
        z = _load_npz(out_path)
        if bool(z["complete"]):
            return {"ablation": {"stat": z["abl"]}, "patch": {"stat": z["patch"]}}
    d_mlp = ctx.w_down.shape[1]
    ids = neuron_control_order(ctx.layer, ctx.neuron, d_mlp)[:N_C5_CONTROLS]
    top = list(core["ablation_windows"])
    pred = float(core["ablation_pred_sign"])
    donors = [p[0] for p in core["patch_pairs"]]
    recips = [p[1] for p in core["patch_pairs"]]
    donor_acts = record_donor_acts(ctx, donors)
    abl, pat = [], []
    t0 = time.time()
    for i, c in enumerate(ids):
        with temporary_hooks(ctx.model) as hm:
            hm.intervene_steer_neurons(ctx.layer, [c], [float(layer_means[c])], mode="clamp")
            obs = _suffix_obs(ctx, top)
        sh, _ = _shift_and_collateral(ctx, obs, top)
        abl.append(float(sh.mean() * pred))
        pat.append(patch_shift_for_neuron(ctx, c, donors, recips, donor_acts))
        if (i + 1) % CHUNK == 0:
            logger.info("    L%d N%d C5 controls %d/%d (%.1f ctrl/s)", ctx.layer, ctx.neuron, i + 1, len(ids), (i + 1) / (time.time() - t0))
    _save_npz(out_path, ids=np.asarray(ids), abl=np.asarray(abl), patch=np.asarray(pat), complete=np.asarray(True))
    return {"ablation": {"stat": np.asarray(abl)}, "patch": {"stat": np.asarray(pat)}}


@torch.inference_mode()
def build_unit_context(model: nn.Module, windows: Sequence[TrajectoryWindow], layer: int, neuron: int, target: str,
                       sigma: float, mean: float, device: torch.device, dtype: torch.dtype, batch: int = 9) -> UnitContext:
    """Cache inputs, prefix residuals, baseline observables and pixel-RMS scales for one unit."""
    x = torch.stack([w.x for w in windows], dim=0).to(device=device, dtype=dtype)
    h = torch.cat([residual_before_block(model, x[i : i + batch], layer) for i in range(0, x.shape[0], batch)], dim=0)
    x_batches = [torch.stack([w.x for w in windows[i : i + batch]], dim=0) for i in range(0, len(windows), batch)]
    base_list, rms_map = _batch_forward_observables(model, x_batches, device, dtype, return_pixel_rms=True)
    base = np.asarray([[b[k] for b in base_list] for k in OBS], dtype=np.float64)
    rms = np.asarray([rms_map[k] for k in OBS], dtype=np.float64)
    _, _, _, down = get_mlp_modules(model, layer)
    w_down = down.weight.detach().float().cpu()
    res_norm = abs(OPERATING_ALPHA) * max(sigma, 1e-6) * (float(w_down[:, neuron].norm().item()) + 1e-12)
    ctx = UnitContext(model, x, h, base, rms, layer, neuron, OBS.index(target), sigma, mean, res_norm, w_down, batch)
    # Exactness check of the prefix cache against the full forward pass (logged by the caller).
    y_full = model(x[:batch]).float()
    y_pref = forward_from_block(model, x[:batch], h[:batch], layer).float()
    ctx.prefix_max_abs_diff = float((y_full - y_pref).abs().max().item())  # type: ignore[attr-defined]
    return ctx


def run_replication(model: nn.Module, windows: Sequence[TrajectoryWindow], frozen: Dict[Tuple[int, int], Dict[str, Any]],
                    layer_means: Dict[int, np.ndarray], out_dir: Path, device: torch.device, dtype: torch.dtype,
                    logger: Any, live: Any = None, max_units: Optional[int] = None) -> Dict[str, Any]:
    """Run (or resume) the confirmatory replication for all seven units and return the family summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unit_stats: List[Dict[str, Any]] = []
    for ui, (L, n, target) in enumerate(REPLICATION_UNITS[: max_units or len(REPLICATION_UNITS)]):
        meta = frozen[(L, n)]
        assert meta["target_observable"] == target, (L, n, meta["target_observable"], target)
        udir = out_dir / f"L{L}_N{n}"
        udir.mkdir(exist_ok=True)
        logger.info("[%d/%d] L%d N%d -> %s (sigma=%.4g, Discovery mean=%.4g)", ui + 1, len(REPLICATION_UNITS), L, n, target, meta["neuron_std"], meta["neuron_mean"])
        ctx = build_unit_context(model, windows, L, n, target, float(meta["neuron_std"]), float(meta["neuron_mean"]), device, dtype)
        logger.info("    prefix-cache exactness: max|full - cached| = %.3g", ctx.prefix_max_abs_diff)  # type: ignore[attr-defined]
        if ctx.prefix_max_abs_diff > 1e-2:  # type: ignore[attr-defined]
            raise RuntimeError("Prefix-cached forward deviates from the full forward pass")
        core_path = udir / "core.json"
        if core_path.exists():
            core = json.loads(core_path.read_text(encoding="utf-8"))
            ctx._op_shift = np.asarray(core["op_shift_traj"])  # type: ignore[attr-defined]
            ctx._op_collat = np.asarray(core["op_collat_traj"])  # type: ignore[attr-defined]
        else:
            core = measure_unit_core(ctx, windows, device, dtype)
            core["prefix_max_abs_diff"] = ctx.prefix_max_abs_diff  # type: ignore[attr-defined]
            core_path.write_text(json.dumps(core, indent=2, default=float), encoding="utf-8")
        logger.info("    core: S=%+.4g | dose=%s | locality=%.3f | patch=%+.4g | ablation(signed)=%+.4g",
                    float(np.mean(core["op_shift_traj"])), [round(v, 4) for v in core["dose_shift_means"]],
                    core["locality_mean"], core["patch_shift"], core["ablation_signed_shift"])
        with torch.inference_mode():
            arms = {arm: run_c2_arm(ctx, arm, udir / f"{arm}.npz", logger, live) for arm in ("neurons", "directions")}
        arms.update(run_c5_arms(ctx, core, layer_means[L], udir / "c5.npz", logger))
        st = summarize_unit(core, arms)
        st.update({"unit": f"L{L} N{n}", "layer": L, "neuron": n, "target_observable": target, "n_windows": len(windows)})
        unit_stats.append(st)
        del ctx
        torch.cuda.empty_cache()
    units = apply_family_holm(unit_stats) if len(unit_stats) == len(REPLICATION_UNITS) else unit_stats
    fam = family_verdict(units) if len(unit_stats) == len(REPLICATION_UNITS) else {"verdict": "incomplete"}
    return {"units": units, "family": fam}


# =====================================================================================================
# Exploratory: the published (amended) validator on the same fresh windows, all 21 frozen candidates
# =====================================================================================================
def run_amended_exploratory(model: nn.Module, windows: Sequence[TrajectoryWindow], frozen_list: Sequence[Dict[str, Any]],
                            layer_means: Dict[int, np.ndarray], out_dir: Path, device: torch.device, dtype: torch.dtype,
                            logger: Any, seed: int = 42, n_controls: int = 100) -> List[Dict[str, Any]]:
    """Re-run `validate_steered_neuron` (2026-12-05 amended criteria, M=100) on fresh windows; resumable per candidate."""
    from gphyt_interp.steering import validate_steered_neuron

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for i, c in enumerate(frozen_list):
        L, n, obs = int(c["layer"]), int(c["neuron"]), str(c["target_observable"])
        path = out_dir / f"L{L}_N{n}_{obs}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        logger.info("  [exploratory %d/%d] amended validator L%d N%d -> %s (M=%d)", i + 1, len(frozen_list), L, n, obs, n_controls)
        res = validate_steered_neuron(
            model=model, test_windows=windows, layer=L, neuron_idx=n, neuron_std=float(c["neuron_std"]),
            neuron_mean=float(c["neuron_mean"]), target_observable=obs, device=device, dtype=dtype,
            alphas=DOSE_ALPHAS, operating_alpha=OPERATING_ALPHA, n_random_controls=n_controls,
            rollout_steps=ROLLOUT_STEPS, seed=seed, layer_neuron_means=layer_means[L].tolist(),
        )
        res.update({"layer": L, "neuron": n, "target_observable": obs})
        path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        rows.append(res)
    return rows


def interleave_by_dataset(windows: Sequence[TrajectoryWindow]) -> List[TrajectoryWindow]:
    """Round-robin interleave windows across datasets (RB, SF, RB, SF, ...) so every prefix covers both."""
    buckets: Dict[str, List[TrajectoryWindow]] = {}
    for w in windows:
        buckets.setdefault(w.dataset_name, []).append(w)
    order = [buckets[k] for k in sorted(buckets)]
    out: List[TrajectoryWindow] = []
    for i in range(max((len(b) for b in order), default=0)):
        out.extend(b[i] for b in order if i < len(b))
    return out


def run5_h6_replicate_main(cfg: Any, variant: str = "XL", dtype_name: str = "bfloat16", normalization: str = "zscore",
                           max_units: Optional[int] = None, skip_exploratory: bool = False) -> Dict[str, Any]:
    """Phase `run5_h6_replicate`: confirmatory replication + exploratory amended re-run on fresh trajectories."""
    from gphyt_interp.experiments import _estimate_layer_neuron_means
    from gphyt_interp.logging_utils import LiveMetricsWriter, setup_run_logger
    from gphyt_interp.model_loader import load_gphyt_model
    from gphyt_interp.pipeline import load_curated_splits, load_ood_all_windows, save_json

    logger = setup_run_logger(f"run5_h6_replicate_{variant}", cfg.logs_dir)
    live = LiveMetricsWriter(cfg.logs_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" and device.type == "cuda" else torch.float32
    t_start = time.time()

    verified = json.loads((cfg.results_dir / f"run1_steering_verified_{variant}.json").read_text(encoding="utf-8"))["verified_neurons"]
    frozen = {(int(v["layer"]), int(v["neuron"])): v for v in verified}

    fresh = interleave_by_dataset(load_ood_all_windows(cfg, ["rayleigh_benard", "shear_flow"], n_steps_output=1,
                                                       max_windows_per_traj=1, normalization=normalization, file_set="replication"))
    prov = {
        "file_set": "replication",
        "n_windows": len(fresh),
        "n_trajectories": len({w.unique_traj_key for w in fresh}),
        "windows": [{"traj": w.unique_traj_key, "t0": int(w.time_idx)} for w in fresh],
        "per_dataset": {d: sum(w.dataset_name == d for w in fresh) for d in sorted({w.dataset_name for w in fresh})},
    }
    logger.info("Fresh replication windows: %d windows / %d trajectories %s (t0=%s)", prov["n_windows"], prov["n_trajectories"],
                prov["per_dataset"], sorted({w["t0"] for w in prov["windows"]}))

    logger.info("Loading GPhyT-%s (%s) on %s", variant, dtype_name, device)
    model = load_gphyt_model(variant, cfg, device=device, dtype=dtype, load_weights=True)
    # Discovery means of every needed layer, computed exactly as in run1_steer (study files, ID datasets, disc[:24]).
    splits = load_curated_splits(cfg, datasets=["rayleigh_benard", "shear_flow"], n_steps_output=1, max_windows_per_traj=4, normalization=normalization)
    needed = sorted({int(v["layer"]) for v in verified})
    layer_means = _estimate_layer_neuron_means(model, splits["discovery"][:24], needed, device, dtype)
    del splits

    out_dir = cfg.results_dir / "run5_h6_replication"
    conf = run_replication(model, fresh, frozen, layer_means, out_dir, device, dtype, logger, live, max_units=max_units)
    payload: Dict[str, Any] = {
        "variant": variant,
        "preregistration": "reports/preregistration-addendum-2026-12-06.md",
        "provenance": prov,
        "constants": {"control_seed": CONTROL_SEED, "n_directions": N_DIRECTIONS, "n_c5_controls": N_C5_CONTROLS,
                      "futility_min_draws": FUTILITY_MIN_DRAWS, "futility_h": FUTILITY_H, "operating_alpha": OPERATING_ALPHA},
        "confirmatory": conf,
    }
    save_json(cfg.results_dir / f"run5_h6_replication_{variant}.json", payload)
    logger.info("CONFIRMATORY family verdict: %s", conf["family"])
    for u in conf["units"]:
        logger.info("  %s: literal=%s strict=%s | C1=%s C2=%s C3=%s C4=%s C5=%s", u["unit"], u.get("replicates_literal"),
                    u.get("replicates_strict"), u["c1"]["pass"], u.get("c2", {}).get("pass"), u["c3"]["pass"],
                    u["c4"]["pass"], u.get("c5", {}).get("pass"))

    if not skip_exploratory and max_units is None:
        logger.info("EXPLORATORY: amended validator (M=100) on all %d frozen candidates", len(verified))
        payload["exploratory_amended"] = run_amended_exploratory(model, fresh, verified, layer_means, out_dir / "amended_M100",
                                                                 device, dtype, logger, seed=cfg.seed)
    payload["wall_clock_hours"] = (time.time() - t_start) / 3600.0
    save_json(cfg.results_dir / f"run5_h6_replication_{variant}.json", payload)
    logger.info("run5_h6_replicate finished in %.2f h", payload["wall_clock_hours"])
    return payload
