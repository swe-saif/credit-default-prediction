"""Smoke test of the leakage experiments on a tiny synthetic two-table dataset (no Kaggle files needed)."""
import numpy as np
import pandas as pd

from credit_risk import study


def _tables(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(100000, 100000 + n)
    risk = rng.normal(0, 1, n)
    application = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": (risk + rng.normal(0, 1, n) > 1.6).astype(int),
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "DAYS_BIRTH": -rng.integers(20 * 365, 70 * 365, n),
        "DAYS_EMPLOYED": np.where(rng.random(n) < 0.1, 365243, -rng.integers(0, 10000, n)),
        "EXT_SOURCE_2": 1 / (1 + np.exp(risk)) + rng.normal(0, 0.05, n),
        "NOISE": rng.normal(0, 1, n),
    })
    k = rng.integers(0, 12, n)  # 0 to 11 child records per applicant
    child = pd.DataFrame({
        "SK_ID_CURR": np.repeat(ids, k),
        "SK_ID_BUREAU": np.arange(k.sum()),
        "AMT_CREDIT_SUM": rng.gamma(2, 1000, k.sum()),
        "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], k.sum()),
    })
    return application, child


def test_joined_rows_copies_applicants():
    application, child = _tables()
    X, y, groups = study.joined_rows(application, child, "SK_ID_BUREAU", "_BUREAU")
    expected = int(np.maximum(child.groupby("SK_ID_CURR").size().reindex(application.SK_ID_CURR, fill_value=0), 1).sum())
    assert len(y) == expected
    assert X.isna().sum().sum() == 0
    assert "SK_ID_CURR" not in X and "SK_ID_BUREAU" not in X


def test_row_split_leaks_and_applicant_split_does_not():
    application, child = _tables()
    X, y, groups = study.joined_rows(application, child, "SK_ID_BUREAU", "_BUREAU")
    splits = study.row_and_group_splits(y, groups, seed=0)
    tr, te = splits["A_row_split"]
    assert np.isin(groups[te], groups[tr]).mean() > 0.5
    tr, te = splits["B_applicant_split"]
    assert not np.isin(groups[te], groups[tr]).any()


def test_run_protocols_produces_summary():
    application, child = _tables()
    X, y, groups = study.joined_rows(application, child, "SK_ID_BUREAU", "_BUREAU")
    res = study.run_protocols(X, y, groups, seeds=[0], models=["lightgbm", "logistic_regression"], n_boot=10)
    assert {r["split"] for r in res["runs"]} == {"A_row_split", "B_applicant_split"}
    assert "inflation_roc_auc" in res["summary"]["lightgbm"]
    leaky = next(r for r in res["runs"] if r["split"] == "A_row_split" and r["model"] == "lightgbm")
    assert leaky["overlap"]["test_rows_seen_in_train"] > 0.5
    assert "gender_gap_F_minus_M" in leaky["fairness"]["flag_top_default_rate"]
