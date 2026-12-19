"""Uncertainty and significance for ROC-AUC.

- group_bootstrap_auc: confidence interval that resamples applicants, not rows. Rows of the same applicant are
  correlated, so a row-level interval would be too narrow whenever an applicant has several rows.
- delong_test: paired comparison of two models scored on the same test rows (DeLong et al., 1988), using the
  fast algorithm of Sun & Xu (2014). It assumes independent rows, so use it on one-row-per-applicant data.
- seed_summary: mean, standard deviation and a t-interval over repeated runs with different seeds.
"""
import math

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score


def group_bootstrap_auc(y_true, prob, groups=None, n_boot=500, seed=0, alpha=0.05):
    """Percentile bootstrap interval for ROC-AUC, resampling whole groups (applicants) with replacement.

    With groups=None every row is its own group (ordinary bootstrap). Returns dict(auc, low, high, se, n_boot).
    """
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    if groups is None:
        groups = np.arange(len(y_true))
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = group_index.max() + 1
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        # How many times each group is drawn; every row inherits its group's count as a weight.
        counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        weights = counts[group_index]
        keep = weights > 0
        aucs[b] = roc_auc_score(y_true[keep], prob[keep], sample_weight=weights[keep])
    low, high = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return {"auc": float(roc_auc_score(y_true, prob)), "low": float(low), "high": float(high),
            "se": float(aucs.std(ddof=1)), "n_boot": n_boot}


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1  # average 1-based rank of the tie block
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _fast_delong(scores, n_pos):
    """scores: array (k models, n rows) with the positive rows first. Returns (aucs, covariance)."""
    k, n = scores.shape
    n_neg = n - n_pos
    pos, neg = scores[:, :n_pos], scores[:, n_pos:]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in scores])
    aucs = tz[:, :n_pos].sum(axis=1) / n_pos / n_neg - (n_pos + 1.0) / 2.0 / n_neg
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / n_pos + sy / n_neg


def delong_test(y_true, prob_a, prob_b):
    """Two-sided paired DeLong test of H0: AUC(a) == AUC(b) on the same rows.

    Returns dict(auc_a, auc_b, diff, se, z, p, ci_low, ci_high) where the CI is for the difference a - b.
    """
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true, kind="mergesort")  # positives first
    scores = np.vstack([np.asarray(prob_a, float)[order], np.asarray(prob_b, float)[order]])
    n_pos = int(y_true.sum())
    aucs, cov = _fast_delong(scores, n_pos)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = math.sqrt(max(var, 0.0))
    z = diff / se if se > 0 else float("inf") * np.sign(diff) if diff else 0.0
    p = float(2 * sps.norm.sf(abs(z))) if se > 0 else (0.0 if diff else 1.0)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "se": se, "z": float(z),
            "p": p, "ci_low": float(diff - 1.96 * se), "ci_high": float(diff + 1.96 * se)}


def seed_summary(values, alpha=0.05):
    """Mean, sample standard deviation and t-interval of a metric over seeds."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(sps.t.ppf(1 - alpha / 2, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "n": n,
            "values": [float(x) for x in v]}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
