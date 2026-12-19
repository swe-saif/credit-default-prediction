"""Checks for credit_risk.stats and credit_risk.leakage_tools on small synthetic data (no CSV files needed)."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk import leakage_tools, stats


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.1
    a = y * 1.0 + rng.normal(0, 1, n)  # informative scorer
    b = y * 0.3 + rng.normal(0, 1, n)  # weaker scorer
    return y.astype(int), a, b


def test_delong_auc_matches_sklearn():
    y, a, b = _data()
    res = stats.delong_test(y, a, b)
    assert res["auc_a"] == pytest.approx(roc_auc_score(y, a), abs=1e-12)
    assert res["auc_b"] == pytest.approx(roc_auc_score(y, b), abs=1e-12)


def test_delong_detects_a_real_difference_and_not_a_fake_one():
    y, a, b = _data()
    assert stats.delong_test(y, a, b)["p"] < 1e-6
    assert stats.delong_test(y, a, a)["p"] == 1.0


def test_delong_handles_ties():
    y, a, _ = _data()
    rounded = np.round(a, 1)  # many tied scores
    assert stats.delong_test(y, rounded, a)["auc_a"] == pytest.approx(roc_auc_score(y, rounded), abs=1e-12)


def test_group_bootstrap_is_wider_when_rows_are_duplicated():
    y, a, _ = _data(n=2000)
    reps = 8  # every entity copied 8 times: the row bootstrap pretends there are 8x more independent rows
    y8, a8, g8 = np.repeat(y, reps), np.repeat(a, reps), np.repeat(np.arange(len(y)), reps)
    rows = stats.group_bootstrap_auc(y8, a8, groups=None, n_boot=200, seed=1)
    grouped = stats.group_bootstrap_auc(y8, a8, groups=g8, n_boot=200, seed=1)
    assert grouped["se"] > 2 * rows["se"]
    assert grouped["low"] < grouped["auc"] < grouped["high"]


def test_seed_summary_and_holm():
    s = stats.seed_summary([0.70, 0.71, 0.72])
    assert s["mean"] == pytest.approx(0.71)
    assert s["low"] < 0.71 < s["high"]
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_overlap_and_expected_overlap():
    report = leakage_tools.overlap_report([1, 1, 2, 3], [3, 4, 4])
    assert report["test_rows_seen_in_train"] == pytest.approx(1 / 3)
    assert report["test_entities_seen_in_train"] == pytest.approx(1 / 2)
    assert leakage_tools.expected_overlap([1, 1, 1], 0.2) == 0.0
    assert leakage_tools.expected_overlap([2], 0.2) == pytest.approx(0.8)
    with pytest.raises(AssertionError):
        leakage_tools.assert_no_group_overlap([1, 2], [2, 3])
