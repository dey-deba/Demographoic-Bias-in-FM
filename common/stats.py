"""Nadeau-Bengio corrected resampled t-test + Holm correction (thesis Section 2.5 / 3.8).

The t-test is taken from the original stat.py. The Holm step was not in the
repo; it is the standard step-down procedure (statsmodels 'holm').
"""
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def corrected_resampled_ttest(scores_a, scores_b, test_ratio: float = 0.1,
                              alternative: str = "two-sided"):
    """Paired test over repeated splits. Pairs with a NaN on either side are dropped.

    alternative: "two-sided", "greater" (A > B) or "less" (A < B).
    Returns (mean_diff, t_stat, p_value, n_pairs).
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    d = a[keep] - b[keep]
    r = len(d)
    if r < 2:
        return float("nan"), float("nan"), float("nan"), r

    mean_d = d.mean()
    var_d = d.var(ddof=1)
    se = np.sqrt((1 / r + test_ratio / (1 - test_ratio)) * var_d)
    if se == 0:
        return float(mean_d), float("nan"), float("nan"), r
    t = mean_d / se
    if alternative == "two-sided":
        p = 2 * (1 - stats.t.cdf(abs(t), r - 1))
    elif alternative == "greater":
        p = 1 - stats.t.cdf(t, r - 1)
    elif alternative == "less":
        p = stats.t.cdf(t, r - 1)
    else:
        raise ValueError(alternative)
    return float(mean_d), float(t), float(p), r


def holm(pvalues, alpha: float = 0.05):
    """Holm-adjusted p-values and rejection flags (NaN p-values are left as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full_like(p, np.nan)
    rej = np.zeros_like(p, dtype=bool)
    ok = np.isfinite(p)
    if ok.any():
        r, a, _, _ = multipletests(p[ok], alpha=alpha, method="holm")
        adj[ok], rej[ok] = a, r
    return adj, rej
