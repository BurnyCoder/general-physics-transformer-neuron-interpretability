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


def unpaired_mannwhitney_and_effect(
    treatment: Sequence[float],
    control: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Unpaired Mann-Whitney U test, Cliff's delta (rank-biserial), and group medians/means.

    Global context:
        Used whenever comparing two independent sets of units (such as native
        neurons vs. independently sampled Haar-random orthogonal directions in
        `subcircuits.py` and `eval_descriptions.py`) where observations have no
        natural 1-to-1 pairing and a paired Wilcoxon test is statistically invalid.
        Cliff's delta equals `(2 * U1) / (n_x * n_y) - 1` in `[-1, +1]`.
    """
    x = np.asarray(treatment, dtype=np.float64)
    y = np.asarray(control, dtype=np.float64)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "cliffs_delta": 0.0,
            "rank_biserial": 0.0,
            "median_treatment": float("nan"),
            "median_control": float("nan"),
            "mean_treatment": float("nan"),
            "mean_control": float("nan"),
            "n_treatment": int(nx),
            "n_control": int(ny),
        }

    # Exact method for small samples without ties is handled automatically by SciPy 'auto'.
    res = stats.mannwhitneyu(x, y, alternative=alternative, method="auto")
    u_stat = float(res.statistic)
    # Rank-biserial / Cliff's delta: positive when treatment tends to exceed control.
    cliffs_delta = float((2.0 * u_stat) / float(nx * ny) - 1.0)
    return {
        "statistic": u_stat,
        "p_value": float(res.pvalue),
        "cliffs_delta": cliffs_delta,
        "rank_biserial": cliffs_delta,
        "median_treatment": float(np.median(x)),
        "median_control": float(np.median(y)),
        "mean_treatment": float(np.mean(x)),
        "mean_control": float(np.mean(y)),
        "n_treatment": int(nx),
        "n_control": int(ny),
    }


def bootstrap_median_ci(
    a: Sequence[float],
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute percentile bootstrap CI for the sample median.

    Local explanation:
        Complements `paired_bootstrap_ci` (mean CI) for skewed distributions
        such as causal ablation-damage recovery scores where preregistration H5
        explicitly specifies the median rather than the mean.
    """
    vals = np.asarray(a, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"median": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    if n == 1:
        v = float(vals[0])
        return {"median": v, "ci_low": v, "ci_high": v, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_meds = np.median(vals[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_meds, [alpha, 1.0 - alpha])
    return {
        "median": float(np.median(vals)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
    }


def permutation_test_against_controls(
    target_effect: float,
    control_effects: Sequence[float],
    two_sided: bool = True,
) -> Dict[str, float]:
    """Exact Monte Carlo p-value, normality diagnostics, robust effect size, and parametric Student-t vs M controls.

    Local explanation:
        Computes:
          1. Exact Phipson & Smyth (2010) non-parametric permutation p-value
             `p = (1 + #{extreme}) / (M + 1)` (distribution-free, lower-bounded
             by `1 / (M + 1)`).
          2. Shapiro-Wilk normality p-value (`shapiro_p`) and unbiased Fisher
             excess kurtosis (`control_excess_kurtosis`) on `control_effects`
             so heavy-tailed control distributions are explicitly flagged before
             interpreting the parametric Student-t prediction-interval p-value.
          3. Robust magnitude metrics: ratio to max control magnitude
             (`ratio_to_max_control`) and MAD-based robust z-score (`robust_z`).
          4. Parametric prediction-interval Student-t p-value (`df = M - 1`,
             valid only when `controls_normal` is True).
    """
    ctrl = np.asarray(control_effects, dtype=np.float64)
    m = len(ctrl)
    if m == 0:
        return {
            "p_value": 1.0,
            "p_value_t": 1.0,
            "z_score": 0.0,
            "robust_z": 0.0,
            "ratio_to_max_control": 0.0,
            "control_mean": float("nan"),
            "control_std": float("nan"),
            "control_median": float("nan"),
            "control_p95": float("nan"),
            "shapiro_p": float("nan"),
            "control_excess_kurtosis": float("nan"),
            "controls_normal": False,
            "m": 0,
        }
    c_mean = float(ctrl.mean())
    c_std = float(ctrl.std(ddof=1)) if m > 1 else 0.0
    c_med = float(np.median(ctrl))
    c_mad = float(np.median(np.abs(ctrl - c_med)))
    c_max_abs = float(np.max(np.abs(ctrl)))
    if two_sided:
        n_extreme = int(np.sum(np.abs(ctrl) >= abs(target_effect)))
    else:
        n_extreme = int(np.sum(ctrl >= target_effect))
    # Exact Phipson & Smyth (2010) permutation p-value (never reports p=0).
    p_val = float((n_extreme + 1) / (m + 1))
    z_score = float((target_effect - c_mean) / c_std) if c_std > 1e-12 else 0.0
    robust_z = float((target_effect - c_med) / (1.4826 * c_mad)) if c_mad > 1e-12 else z_score
    ratio_to_max = float(abs(target_effect) / max(c_max_abs, 1e-12))

    # Normality diagnostic on control draws so heavy-tailed Student-t violations are never hidden.
    if 3 <= m <= 5000 and c_std > 1e-12:
        shapiro_p = float(stats.shapiro(ctrl).pvalue)
    else:
        shapiro_p = float("nan")
    if m >= 4 and c_std > 1e-12:
        ctrl_kurt = float(stats.kurtosis(ctrl, fisher=True, bias=False))
    else:
        ctrl_kurt = float("nan")
    controls_normal = bool(np.isfinite(shapiro_p) and shapiro_p >= 0.05)

    if m > 1 and c_std > 1e-12:
        t_stat = (target_effect - c_mean) / (c_std * np.sqrt(1.0 + 1.0 / m))
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1)) if two_sided else float(stats.t.sf(t_stat, df=m - 1))
    else:
        p_t = p_val
    return {
        "p_value": p_val,
        "p_value_t": p_t,
        "z_score": z_score,
        "robust_z": robust_z,
        "ratio_to_max_control": ratio_to_max,
        "control_mean": c_mean,
        "control_std": c_std,
        "control_median": c_med,
        "control_p95": float(np.quantile(np.abs(ctrl), 0.95)),
        "shapiro_p": shapiro_p,
        "control_excess_kurtosis": ctrl_kurt,
        "controls_normal": controls_normal,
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


def exact_spearman(x: Sequence[float], y: Sequence[float], alternative: str = "two-sided") -> Dict[str, float]:
    """Spearman rho with an EXACT permutation p-value (all n! pairings; use only for small n <= 9).

    Local explanation:
        `scipy.stats.spearmanr` uses a t-approximation that is unreliable for n = 4..7. Following the
        Spearman example in the SciPy `permutation_test` docs
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html),
        `permutation_type="pairings"` with `n_resamples=np.inf` enumerates every pairing exactly.
        For n = 4 and rho = 1 the one-sided p is 1/24; for n = 7 the two-sided p is 2/5040.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rho = float(stats.spearmanr(xa, ya).statistic)
    res = stats.permutation_test(
        (xa,),
        lambda xs: stats.spearmanr(xs, ya).statistic,
        permutation_type="pairings",
        n_resamples=np.inf,
        alternative=alternative,
    )
    return {"rho": rho, "p_exact": float(res.pvalue), "n": int(len(xa)), "alternative": alternative}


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
