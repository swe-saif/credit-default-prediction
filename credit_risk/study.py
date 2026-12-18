"""Experiments for the paper on join (group) leakage. Every result is written to reports/study/.

Run from the project root (needs application_train.csv and bureau.csv; previous_application.csv is optional):

    python -m credit_risk.study                          # everything, 5 seeds (about 1.5-2 h on a laptop)
    python -m credit_risk.study --only protocols capacity
    python -m credit_risk.study --sample-applicants 40000 --seeds 0 1   # quick test run

Experiments
  protocols  Protocol A (random row split of the joined rows) vs Protocol B (same rows, split by applicant),
             over several seeds and five models. Also: seen-vs-unseen applicants inside the leaky test set,
             leakage by number of bureau records per applicant, applicant-level bootstrap intervals, and
             (first seed) how leakage changes feature attributions and group fairness metrics.
  capacity   Leakage gap as model capacity grows (tree depth / number of leaves).
  corrected  Protocol C (one row per applicant): several seeds, five models, paired DeLong tests, 5-fold CV,
             calibration, and threshold tuning vs class weights vs SMOTE.
  compact    The deployed 15-input model: fairness by gender and age without/with gender and with group
             thresholds, and how well the 15 inputs predict gender (proxy check).
  table2     Protocols A and B repeated with previous_application.csv instead of bureau.csv (skipped if absent).
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config, data, evaluate, leakage_tools, stats
from .features import build_preprocessor

OUT = config.REPORTS_DIR / "study"
DEFAULT_SEEDS = [0, 1, 2, 3, 42]
MODEL_NAMES = ["random_forest", "lightgbm", "xgboost", "logistic_regression", "catboost"]
RECORD_BINS = [(1, 1, "1"), (2, 5, "2-5"), (6, 15, "6-15"), (16, 10**6, "16+")]
AGE_BANDS = [(0, 30, "<30"), (30, 50, "30-49"), (50, 200, "50+")]


# ----------------------------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def save(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(to_jsonable(payload), indent=2))
    log(f"saved reports/study/{name}.json")


def make_model(name, seed, **params):
    """The replicated study's settings (100 trees, library defaults) unless params override them."""
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, **params)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=-1, verbose=-1, **params)
    if name == "xgboost":
        return XGBClassifier(n_estimators=100, random_state=seed, n_jobs=-1, eval_metric="logloss", **params)
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if name == "catboost":
        return CatBoostClassifier(iterations=100, random_seed=seed, verbose=0, thread_count=-1,
                                  allow_writing_files=False, **params)
    raise ValueError(name)


def scores_at(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {"threshold": float(threshold), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "flag_rate": float(pred.mean())}


def safe_auc(y, prob):
    return float(roc_auc_score(y, prob)) if 0 < np.sum(y) < len(y) else None


def group_rates(y, prob, threshold, groups):
    """TPR, FPR and flag rate per group at one threshold."""
    pred = prob >= threshold
    out = {}
    for g in pd.unique(groups):
        m = groups == g
        pos, neg = (y == 1) & m, (y == 0) & m
        out[str(g)] = {"n": int(m.sum()), "default_rate": float(y[m].mean()),
                       "tpr": float(pred[pos].mean()) if pos.any() else None,
                       "fpr": float(pred[neg].mean()) if neg.any() else None,
                       "flag_rate": float(pred[m].mean()), "auc": safe_auc(y[m], prob[m])}
    return out


def gaps(rates, a, b):
    if a not in rates or b not in rates:
        return None
    return {"tpr_gap": rates[a]["tpr"] - rates[b]["tpr"], "fpr_gap": rates[a]["fpr"] - rates[b]["fpr"],
            "flag_rate_gap": rates[a]["flag_rate"] - rates[b]["flag_rate"]}


def age_band(days_birth):
    years = -np.asarray(days_birth, dtype=float) / 365.25
    band = np.full(len(years), "", dtype=object)
    for lo, hi, label in AGE_BANDS:
        band[(years >= lo) & (years < hi)] = label
    return band


def attributions(model_name, model, X_sample):
    """Mean |contribution| per feature (TreeSHAP values from the libraries themselves)."""
    if model_name == "lightgbm":
        contrib = model.predict(X_sample, pred_contrib=True)[:, :-1]
    elif model_name == "xgboost":
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(X_sample), pred_contribs=True)[:, :-1]
    else:
        return None
    return pd.Series(np.abs(contrib).mean(axis=0), index=X_sample.columns)


def compare_rankings(a, b, top=15):
    rho = spearmanr(a.values, b.loc[a.index].values).statistic
    top_a, top_b = set(a.nlargest(top).index), set(b.nlargest(top).index)
    return {"spearman": float(rho), f"top{top}_overlap": len(top_a & top_b),
            "top10_a": a.nlargest(10).index.tolist(), "top10_b": b.nlargest(10).index.tolist()}


# -------------------------------------------------------------------------------------------- data building

def load_application(sample_applicants=None):
    application = data.load_csv(config.APPLICATION_FILE)
    if sample_applicants and sample_applicants < len(application):
        application = application.sample(n=sample_applicants, random_state=0).reset_index(drop=True)
        log(f"  using a random sample of {len(application):,} applicants")
    return application


def joined_rows(application, child, child_id, suffix):
    """The original study's construction: row-level left join, then preprocessing fitted on all rows.

    Identical to credit_risk.leakage_check.original_preprocessing, but for any one-to-many child table.
    """
    child = child[child[config.ID_COL].isin(application[config.ID_COL])]
    df = application.merge(child, on=config.ID_COL, how="left", suffixes=("", suffix))
    groups = df[config.ID_COL].to_numpy()
    df = df.drop(columns=[c for c in (child_id, config.ID_COL) if c in df.columns])
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(config.DAYS_EMPLOYED_PLACEHOLDER, np.nan)
    text_cols = df.select_dtypes(exclude="number").columns
    for col in df.columns.difference(text_cols).drop(config.TARGET):
        df[col] = df[col].fillna(df[col].mean())
    for col in text_cols:
        df[col] = LabelEncoder().fit_transform(df[col].fillna("Data_Not_Available").astype(str))
    y = df.pop(config.TARGET).to_numpy()
    return df.astype(np.float32), y, groups


def row_and_group_splits(y, groups, seed, test_size=0.2):
    idx = np.arange(len(y))
    row = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    grp = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(idx, y, groups))
    return {"A_row_split": row, "B_applicant_split": grp}


# ------------------------------------------------------------------------------------------- experiments

def run_protocols(X, y, groups, seeds, models, n_boot, tag="protocols"):
    """Protocol A vs B, repeated over seeds. Detailed diagnostics on the first seed."""
    sizes = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    gender = X["CODE_GENDER"].to_numpy() if "CODE_GENDER" in X else None  # LabelEncoder codes: F=0, M=1, XNA=2
    ages = age_band(X["DAYS_BIRTH"].to_numpy()) if "DAYS_BIRTH" in X else None
    _, k = np.unique(groups, return_counts=True)
    result = {"rows": len(y), "applicants": int(len(k)), "default_rate": float(y.mean()),
              "expected_overlap_row_split": leakage_tools.expected_overlap(k, 0.2), "seeds": seeds, "runs": []}
    attributions_by_split = {}
    for s_i, seed in enumerate(seeds):
        detailed = s_i == 0
        for split_name, (tr, te) in row_and_group_splits(y, groups, seed).items():
            overlap = leakage_tools.overlap_report(groups[tr], groups[te])
            seen = np.isin(groups[te], groups[tr])
            for name in models:
                t0 = time.perf_counter()
                model = make_model(name, seed)
                model.fit(X.iloc[tr], y[tr])
                prob = model.predict_proba(X.iloc[te])[:, 1]
                y_te = y[te]
                run = {"seed": seed, "split": split_name, "model": name, "overlap": overlap,
                       "roc_auc": float(roc_auc_score(y_te, prob)), "pr_auc": float(average_precision_score(y_te, prob)),
                       "at_0.5": scores_at(y_te, prob, 0.5), "train_seconds": round(time.perf_counter() - t0, 1)}
                if split_name == "A_row_split":
                    run["auc_seen_applicants"] = safe_auc(y_te[seen], prob[seen])
                    run["auc_unseen_applicants"] = safe_auc(y_te[~seen], prob[~seen])
                    run["share_seen"] = float(seen.mean())
                run["auc_by_records"] = {
                    label: {"rows": int(((sizes[te] >= lo) & (sizes[te] <= hi)).sum()),
                            "auc": safe_auc(y_te[(sizes[te] >= lo) & (sizes[te] <= hi)],
                                            prob[(sizes[te] >= lo) & (sizes[te] <= hi)])}
                    for lo, hi, label in RECORD_BINS}
                if detailed:
                    run["bootstrap"] = stats.group_bootstrap_auc(y_te, prob, groups=groups[te], n_boot=n_boot, seed=seed)
                    flag_threshold = float(np.quantile(prob, 1 - y[tr].mean()))  # flag as many as expected defaulters
                    run["fairness"] = {}
                    for label, thr in (("flag_top_default_rate", flag_threshold), ("threshold_0.5", 0.5)):
                        entry = {}
                        if gender is not None:
                            g_te = np.where(gender[te] == 0, "F", np.where(gender[te] == 1, "M", "other"))
                            entry["gender"] = group_rates(y_te, prob, thr, g_te)
                            entry["gender_gap_F_minus_M"] = gaps(entry["gender"], "F", "M")
                        if ages is not None:
                            entry["age"] = group_rates(y_te, prob, thr, ages[te])
                            entry["age_gap_<30_minus_50+"] = gaps(entry["age"], "<30", "50+")
                        run["fairness"][label] = entry
                    sample = X.iloc[te].sample(n=min(20000, len(te)), random_state=seed)
                    att = attributions(name, model, sample)
                    if att is not None:
                        attributions_by_split.setdefault(name, {})[split_name] = att
                    elif hasattr(model, "feature_importances_"):
                        attributions_by_split.setdefault(name, {})[split_name] = pd.Series(
                            model.feature_importances_, index=X.columns)
                result["runs"].append(run)
                log(f"  {tag} seed {seed} {split_name:<17} {name:<19} ROC-AUC {run['roc_auc']:.4f} ({run['train_seconds']:.0f}s)")
                del model
                gc.collect()
    result["attribution_comparison"] = {
        name: compare_rankings(d["A_row_split"], d["B_applicant_split"])
        for name, d in attributions_by_split.items() if len(d) == 2}
    result["attribution_top"] = {
        name: {split: s.nlargest(20).to_dict() for split, s in d.items()} for name, d in attributions_by_split.items()}
    result["summary"] = summarise_protocols(result["runs"], models)
    return result


def summarise_protocols(runs, models):
    df = pd.DataFrame([{"seed": r["seed"], "split": r["split"], "model": r["model"], "roc_auc": r["roc_auc"],
                        "pr_auc": r["pr_auc"], "recall": r["at_0.5"]["recall"]} for r in runs])
    out = {}
    for name in models:
        d = df[df.model == name]
        a = d[d.split == "A_row_split"].set_index("seed")
        b = d[d.split == "B_applicant_split"].set_index("seed")
        common = a.index.intersection(b.index)
        out[name] = {
            "A_roc_auc": stats.seed_summary(a.roc_auc), "B_roc_auc": stats.seed_summary(b.roc_auc),
            "inflation_roc_auc": stats.seed_summary(a.roc_auc[common] - b.roc_auc[common]),
            "A_recall_0.5": stats.seed_summary(a.recall), "B_recall_0.5": stats.seed_summary(b.recall),
        }
    # Ranking agreement between A and B for every seed (Kendall's tau over models).
    from scipy.stats import kendalltau
    taus = []
    for seed in sorted(df.seed.unique()):
        d = df[df.seed == seed].pivot(index="model", columns="split", values="roc_auc").dropna()
        if len(d) >= 2:
            taus.append(float(kendalltau(d["A_row_split"], d["B_applicant_split"]).statistic))
    out["kendall_tau_A_vs_B"] = stats.seed_summary(taus) if taus else None
    return out


def run_capacity(X, y, groups, seeds, meta=None):
    """Leakage gap as model capacity grows. Saves after every setting and skips settings already saved."""
    grids = {"random_forest": ("max_depth", [4, 8, 16, None]),
             "lightgbm": ("num_leaves", [7, 31, 255, 2047]),
             "xgboost": ("max_depth", [2, 4, 6, 10])}  # depth 16 needs more than 8 GB on the full data
    path = OUT / "capacity.json"
    out = json.loads(path.read_text()) if path.exists() else {**(meta or {}), "seeds": seeds, "runs": []}
    done = {(r["seed"], r["model"], str(r["value"])) for r in out["runs"]}
    for seed in seeds:
        splits = row_and_group_splits(y, groups, seed)
        for name, (param, values) in grids.items():
            for value in values:
                if (seed, name, "None" if value is None else str(value)) in done:
                    continue
                row = {"seed": seed, "model": name, "param": param, "value": "None" if value is None else value}
                for split_name, (tr, te) in splits.items():
                    model = make_model(name, seed, **{param: value})
                    model.fit(X.iloc[tr], y[tr])
                    row[split_name] = float(roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1]))
                    sub = tr[:200000]
                    row[split_name + "_train_auc"] = float(roc_auc_score(y[sub], model.predict_proba(X.iloc[sub])[:, 1]))
                    del model
                    gc.collect()
                row["gap"] = row["A_row_split"] - row["B_applicant_split"]
                out["runs"].append(row)
                save("capacity", out)
                log(f"  capacity seed {seed} {name:<14} {param}={row['value']!s:<5} A {row['A_row_split']:.4f} "
                    f"B {row['B_applicant_split']:.4f} gap {row['gap']:+.4f}")
    return out


def corrected_table(sample_applicants):
    application = load_application(sample_applicants)
    bureau = data.load_csv(config.BUREAU_FILE)
    table = data.build_applicant_table(application, bureau)
    return table


def build_c_pipeline(name, seed, **params):
    return Pipeline([("preprocess", build_preprocessor()), ("model", make_model(name, seed, **params))])


def calibration(y, prob, bins=10):
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            table.append({"mean_predicted": float(prob[m].mean()), "observed_rate": float(y[m].mean()), "n": int(m.sum())})
            ece += m.mean() * abs(prob[m].mean() - y[m].mean())
    return {"brier": float(brier_score_loss(y, prob)), "ece": float(ece), "bins": table}


def run_corrected(table, seeds, models, n_boot):
    X = table.drop(columns=[config.ID_COL, config.TARGET])
    y = table[config.TARGET].to_numpy()
    out = {"applicants": len(y), "inputs": X.shape[1], "seeds": seeds, "runs": [], "delong": [], "cv": [],
           "imbalance": [], "calibration": {}}
    for s_i, seed in enumerate(seeds):
        X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest, test_size=config.VAL_SIZE, stratify=y_rest, random_state=seed)
        probs = {}
        for name in models:
            t0 = time.perf_counter()
            pipe = build_c_pipeline(name, seed).fit(X_train, y_train)
            threshold = evaluate.pick_threshold(y_val, pipe.predict_proba(X_val)[:, 1])
            prob = pipe.predict_proba(X_test)[:, 1]
            probs[name] = prob
            run = {"seed": seed, "model": name, "roc_auc": float(roc_auc_score(y_test, prob)),
                   "pr_auc": float(average_precision_score(y_test, prob)),
                   "at_tuned": scores_at(y_test, prob, threshold), "at_0.5": scores_at(y_test, prob, 0.5),
                   "train_seconds": round(time.perf_counter() - t0, 1)}
            if s_i == 0:
                run["bootstrap"] = stats.group_bootstrap_auc(y_test, prob, n_boot=n_boot, seed=seed)
                out["calibration"][name] = calibration(y_test, prob)
            out["runs"].append(run)
            log(f"  corrected seed {seed} {name:<19} ROC-AUC {run['roc_auc']:.4f} ({run['train_seconds']:.0f}s)")
        pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
        tests = [stats.delong_test(y_test, probs[a], probs[b]) for a, b in pairs]
        adjusted = stats.holm([t["p"] for t in tests])
        for (a, b), t, p_adj in zip(pairs, tests, adjusted):
            out["delong"].append({"seed": seed, "model_a": a, "model_b": b, **t, "p_holm": p_adj})
        if s_i == 0:
            out["imbalance"] = run_imbalance(X_train, y_train, X_val, y_val, X_test, y_test, seed)
    # 5-fold stratified cross-validation on the whole table (one row per applicant, so folds never share one).
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seeds[0])
    for f, (tr, te) in enumerate(folds.split(X, y)):
        for name in models:
            pipe = build_c_pipeline(name, seeds[0]).fit(X.iloc[tr], y[tr])
            auc = float(roc_auc_score(y[te], pipe.predict_proba(X.iloc[te])[:, 1]))
            out["cv"].append({"fold": f, "model": name, "roc_auc": auc})
            log(f"  corrected 5-fold CV fold {f} {name:<19} ROC-AUC {auc:.4f}")
    df = pd.DataFrame(out["runs"])
    out["summary"] = {name: {"roc_auc": stats.seed_summary(df[df.model == name].roc_auc),
                             "pr_auc": stats.seed_summary(df[df.model == name].pr_auc),
                             "recall_tuned": stats.seed_summary([r["at_tuned"]["recall"] for r in out["runs"] if r["model"] == name]),
                             "cv_roc_auc": stats.seed_summary([c["roc_auc"] for c in out["cv"] if c["model"] == name])}
                      for name in models}
    return out


def run_imbalance(X_train, y_train, X_val, y_val, X_test, y_test, seed):
    """Threshold tuning vs class weights vs SMOTE (on training data only), all with LightGBM."""
    variants = {"threshold_tuning": {}, "class_weight_balanced": {"class_weight": "balanced"}}
    results = []
    for label, params in variants.items():
        pipe = build_c_pipeline("lightgbm", seed, **params).fit(X_train, y_train)
        results.append(_imbalance_entry(label, pipe, X_val, y_val, X_test, y_test))
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        # imblearn does not accept a nested Pipeline, so the preprocessing steps are listed one by one.
        steps = build_preprocessor().steps + [("smote", SMOTE(random_state=seed)), ("model", make_model("lightgbm", seed))]
        pipe = ImbPipeline(steps).fit(X_train, y_train)
        results.append(_imbalance_entry("smote_train_only", pipe, X_val, y_val, X_test, y_test))
    except ImportError:
        log("  imbalanced-learn not installed; SMOTE comparison skipped (pip install imbalanced-learn)")
    return results


def _imbalance_entry(label, pipe, X_val, y_val, X_test, y_test):
    threshold = evaluate.pick_threshold(y_val, pipe.predict_proba(X_val)[:, 1])
    prob = pipe.predict_proba(X_test)[:, 1]
    entry = {"method": label, "roc_auc": float(roc_auc_score(y_test, prob)),
             "pr_auc": float(average_precision_score(y_test, prob)), "brier": float(brier_score_loss(y_test, prob)),
             "at_tuned": scores_at(y_test, prob, threshold), "at_0.5": scores_at(y_test, prob, 0.5)}
    log(f"  imbalance {label:<22} ROC-AUC {entry['roc_auc']:.4f} recall@tuned {entry['at_tuned']['recall']:.3f}")
    return entry


def run_compact(table):
    """Fairness and calibration of the deployed 15-input model; same split and seed as export_model.py."""
    from .export_model import DEPLOY_FEATURES
    seed = config.RANDOM_STATE
    y = table[config.TARGET].to_numpy()
    gender = table["CODE_GENDER"].to_numpy()
    ages = age_band(table["DAYS_BIRTH"].to_numpy())
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=config.VAL_SIZE, stratify=y[rest], random_state=seed)
    out = {"features": DEPLOY_FEATURES, "variants": {}}
    for label, feats in (("without_gender (deployed)", DEPLOY_FEATURES),
                         ("with_gender", DEPLOY_FEATURES + ["CODE_GENDER"])):
        X = table[feats]
        pipe = build_c_pipeline("lightgbm", seed).fit(X.iloc[train], y[train])
        p_val, p_test = pipe.predict_proba(X.iloc[val])[:, 1], pipe.predict_proba(X.iloc[test])[:, 1]
        thr = evaluate.pick_threshold(y[val], p_val)
        entry = {"roc_auc": float(roc_auc_score(y[test], p_test)), "overall": scores_at(y[test], p_test, thr),
                 "gender": group_rates(y[test], p_test, thr, gender[test]),
                 "age": group_rates(y[test], p_test, thr, ages[test]), "calibration": calibration(y[test], p_test)}
        entry["gender_gap_F_minus_M"] = gaps(entry["gender"], "F", "M")
        out["variants"][label] = entry
        if label.startswith("without"):
            # Group thresholds: per-gender cut-offs that give each gender the overall validation TPR.
            target_tpr = ((p_val >= thr) & (y[val] == 1)).sum() / max((y[val] == 1).sum(), 1)
            group_thr = {}
            for g in ("F", "M"):
                pos = p_val[(gender[val] == g) & (y[val] == 1)]
                group_thr[g] = float(np.quantile(pos, 1 - target_tpr)) if len(pos) else thr
            thr_vec = np.array([group_thr.get(g, thr) for g in gender[test]])
            pred = (p_test >= thr_vec).astype(int)
            rates = {}
            for g in ("F", "M"):
                m = gender[test] == g
                pos, neg = m & (y[test] == 1), m & (y[test] == 0)
                rates[g] = {"tpr": float(pred[pos].mean()), "fpr": float(pred[neg].mean()), "flag_rate": float(pred[m].mean())}
            out["variants"]["without_gender_group_thresholds"] = {
                "thresholds": group_thr, "gender": rates, "overall": {
                    "precision": precision_score(y[test], pred, zero_division=0),
                    "recall": recall_score(y[test], pred), "f1": f1_score(y[test], pred)},
                "gender_gap_F_minus_M": gaps(rates, "F", "M")}
        log(f"  compact {label:<26} ROC-AUC {entry['roc_auc']:.4f} TPR gap F-M {entry['gender_gap_F_minus_M']['tpr_gap']:+.3f}")
    # Proxy check: how well do the 15 deployed inputs predict gender?
    m = np.isin(gender, ["F", "M"])
    g_bin = (gender == "M").astype(int)
    pipe = build_c_pipeline("lightgbm", seed).fit(table[DEPLOY_FEATURES].iloc[train[m[train]]], g_bin[train[m[train]]])
    tm = test[m[test]]
    out["gender_proxy_auc"] = float(roc_auc_score(g_bin[tm], pipe.predict_proba(table[DEPLOY_FEATURES].iloc[tm])[:, 1]))
    log(f"  compact proxy check: the 15 inputs predict gender with ROC-AUC {out['gender_proxy_auc']:.3f}")
    return out


# --------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=["protocols", "capacity", "corrected", "compact", "table2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--capacity-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument("--sample-applicants", type=int, default=None, help="use a random subset (for quick tests)")
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args(argv)
    todo = args.only or ["protocols", "capacity", "corrected", "compact", "table2"]
    start = time.perf_counter()
    meta = {"sample_applicants": args.sample_applicants, "seeds": args.seeds, "models": args.models}

    if {"protocols", "capacity"} & set(todo):
        log("Building the joined bureau rows (original construction)")
        application = load_application(args.sample_applicants)
        X, y, groups = joined_rows(application, data.load_csv(config.BUREAU_FILE), "SK_ID_BUREAU", "_BUREAU")
        del application
        gc.collect()
        log(f"  {len(y):,} rows, {X.shape[1]} inputs, {len(np.unique(groups)):,} applicants")
        if "protocols" in todo:
            save("protocols", {**meta, **run_protocols(X, y, groups, args.seeds, args.models, args.n_boot)})
        if "capacity" in todo:
            run_capacity(X, y, groups, args.capacity_seeds, meta)
        del X, y, groups
        gc.collect()

    if {"corrected", "compact"} & set(todo):
        log("Building the one-row-per-applicant table")
        table = corrected_table(args.sample_applicants)
        if "corrected" in todo:
            save("corrected", {**meta, **run_corrected(table, args.seeds, args.models, args.n_boot)})
        if "compact" in todo:
            save("compact", {**meta, **run_compact(table)})
        del table
        gc.collect()

    if "table2" in todo:
        prev_file = config.DATA_DIR / "previous_application.csv"
        if not prev_file.exists():
            log("previous_application.csv not found; table2 skipped (download it from Kaggle to run it)")
        else:
            log("Building joined previous-application rows")
            application = load_application(args.sample_applicants)
            X, y, groups = joined_rows(application, data.load_csv(prev_file), "SK_ID_PREV", "_PREV")
            del application
            gc.collect()
            log(f"  {len(y):,} rows, {X.shape[1]} inputs")
            models = [m for m in args.models if m != "logistic_regression"]
            save("table2_previous_application",
                 {**meta, **run_protocols(X, y, groups, args.seeds[:3], models, args.n_boot, tag="table2")})
    log(f"Done in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
