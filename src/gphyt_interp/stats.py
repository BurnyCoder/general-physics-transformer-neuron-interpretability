"""
Trajectory-clustered statistical inference, confidence intervals, and multiple-testing correction.

Global context:
    Spatiotemporal tokens within one simulation trajectory are strongly
    correlated; treating tokens as i.i.d. inflates significance (Lones, 2021,
    arXiv:2108.02497). Every confidence interval and p-value in this project
    aggregates or resamples at the independent trajectory level and applies
    Holm-Bonferroni family-wise error control.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float] | None = None,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired trajectory-level bootstrap mean and percentile CI.

    Local explanation:
        If `b` is provided, computes the CI for the paired difference `a - b`
        (preserving within-trajectory pairing); otherwise computes the CI for
        the mean of `a`.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    vals = arr_a - np.asarray(b, dtype=np.float64) if b is not None else arr_a
    n = len(vals)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan"), "n": 0}
    if n == 1:
        v = float(vals[0])
        return {"mean": v, "ci_low": v, "ci_high": v, "std": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = vals[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": float(vals.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(vals.std(ddof=1)),
        "n": int(n),
    }


def paired_wilcoxon_and_effect(
    treatment: Sequence[float],
    control: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test, paired Cohen's d, and rank-biserial correlation."""
    x = np.asarray(treatment, dtype=np.float64)
    y = np.asarray(control, dtype=np.float64)
    diff = x - y
    n = len(diff)
    std = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohens_d = float(diff.mean() / std) if std > 1e-12 else (0.0 if abs(diff.mean()) < 1e-12 else float(np.sign(diff.mean()) * 1e6))

    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "cohens_d": 0.0, "rank_biserial": 0.0, "n": int(n)}

    res = stats.wilcoxon(nonzero, alternative=alternative, zero_method="wilcox")
    # Rank-biserial correlation r = (W+ - W-) / (n*(n+1)/2)
    ranks = stats.rankdata(np.abs(nonzero))
    w_pos = float(ranks[nonzero > 0].sum())
    w_neg = float(ranks[nonzero < 0].sum())
    total = float(len(nonzero) * (len(nonzero) + 1) / 2.0)
    r_rb = (w_pos - w_neg) / total if total > 0 else 0.0
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "cohens_d": cohens_d,
        "rank_biserial": float(r_rb),
        "n": int(n),
    }


def permutation_test_against_controls(
    target_effect: float,
    control_effects: Sequence[float],
    two_sided: bool = True,
) -> Dict[str, float]:
    """Exact Monte Carlo p-value, prediction-interval Student-t p-value, and z-score vs M controls.

    Local explanation:
        Computes both (1) Phipson & Smyth (2010) non-parametric permutation
        p-value `p = (1 + #{|ctrl| >= |target|}) / (M + 1)` and (2) parametric
        prediction-interval Student-t p-value (`df = M - 1`,
        `t = (target - c_mean) / (c_std * sqrt(1 + 1/M))`) so finite-M runs
        (e.g., M=30 where non-parametric p >= 1/31) retain resolution in the
        extreme tail while preserving exact distribution-free inference.
    """
    ctrl = np.asarray(control_effects, dtype=np.float64)
    m = len(ctrl)
    if m == 0:
        return {
            "p_value": 1.0,
            "p_value_t": 1.0,
            "z_score": 0.0,
            "control_mean": float("nan"),
            "control_std": float("nan"),
            "m": 0,
        }
    c_mean = float(ctrl.mean())
    c_std = float(ctrl.std(ddof=1)) if m > 1 else 0.0
    if two_sided:
        n_extreme = int(np.sum(np.abs(ctrl) >= abs(target_effect)))
    else:
        n_extreme = int(np.sum(ctrl >= target_effect))
    p_val = float((n_extreme + 1) / (m + 1))
    z_score = float((target_effect - c_mean) / c_std) if c_std > 1e-12 else 0.0
    if m > 1 and c_std > 1e-12:
        t_stat = (target_effect - c_mean) / (c_std * np.sqrt(1.0 + 1.0 / m))
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1)) if two_sided else float(stats.t.sf(t_stat, df=m - 1))
    else:
        p_t = p_val
    return {
        "p_value": p_val,
        "p_value_t": p_t,
        "z_score": z_score,
        "control_mean": c_mean,
        "control_std": c_std,
        "control_p95": float(np.quantile(np.abs(ctrl), 0.95)),
        "m": int(m),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def gini_coefficient(values: Sequence[float]) -> float:
    """Compute Gini concentration coefficient in `[0, 1]` on non-negative weights (reader localization)."""
    x = np.abs(np.asarray(values, dtype=np.float64))
    if x.size == 0 or np.all(x == 0):
        return 0.0
    x_sorted = np.sort(x)
    n = x_sorted.size
    cum = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(cum * x_sorted) / (n * np.sum(x_sorted))) - (n + 1.0) / n)


def aggregate_by_trajectory(
    values: Sequence[float],
    trajectory_ids: Sequence[Any],
) -> Tuple[List[Any], List[float]]:
    """Collapse per-window metrics into independent per-trajectory means before hypothesis testing."""
    buckets: Dict[Any, List[float]] = {}
    for v, tid in zip(values, trajectory_ids):
        buckets.setdefault(tid, []).append(float(v))
    sorted_ids = sorted(buckets.keys(), key=str)
    means = [float(np.mean(buckets[tid])) for tid in sorted_ids]
    return sorted_ids, means
