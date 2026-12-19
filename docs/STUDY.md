# Leakage study: how to run it

The study code extends the original leakage check with everything the paper needs: repeated seeds, uncertainty intervals, significance tests, mechanism experiments, more models, and fairness checks. It closes gaps G1–G8 and G11–G13 of [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md).

## Files

| File | What it does |
|---|---|
| `credit_risk/study.py` | Runs the experiments and writes `reports/study/*.json` |
| `credit_risk/study_report.py` | Draws the figures and writes `reports/study/SUMMARY.md` from the JSON files |
| `credit_risk/stats.py` | Applicant-level bootstrap intervals, paired DeLong test, seed summaries, Holm correction |
| `credit_risk/leakage_tools.py` | Reusable checks: overlap between train and test entities, expected overlap before splitting, a guard that raises on overlap |
| `tests/test_stats.py`, `tests/test_study.py` | Automated tests on synthetic data (no Kaggle files needed) |
| `requirements-study.txt` | Extra packages: scipy, catboost, imbalanced-learn, pytest |

## Run

From the project root, in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-study.txt
python -m pytest tests                      # 9 tests, about 2 minutes
python -m credit_risk.study                 # everything; about 2-3 hours
python -m credit_risk.study_report          # figures + SUMMARY.md
```

Useful options:

```powershell
python -m credit_risk.study --only protocols capacity      # run some experiments only
python -m credit_risk.study --sample-applicants 20000 --seeds 0 1   # 1-minute test run
python -m credit_risk.study --models lightgbm xgboost      # fewer models
```

To include the second auxiliary table, download `previous_application.csv` from the Kaggle competition into the project folder and run `python -m credit_risk.study --only table2`.

## Experiments and the gaps they close

| Experiment | What it measures | Gap |
|---|---|---|
| `protocols` | Protocol A (random row split of the joined rows) vs Protocol B (same rows, split by applicant), 5 seeds × 5 models (Random Forest, LightGBM, XGBoost, logistic regression, CatBoost) | G1, G4, G7 |
| | Inside the leaky test set: ROC-AUC for applicants also in training vs unseen applicants | G1 |
| | ROC-AUC by number of bureau records per applicant (1 / 2–5 / 6–15 / 16+) | G3 |
| | Applicant-level bootstrap 95% intervals (first seed) | G7 |
| | Feature attributions (TreeSHAP) and gender / age fairness gaps under A vs B (first seed) | G5 |
| `capacity` | Leakage gap as tree depth or number of leaves grows | G2 |
| `corrected` | Protocol C (one row per applicant), 5 seeds × 5 models, paired DeLong tests with Holm correction, 5-fold CV, calibration (Brier, ECE), threshold tuning vs class weights vs SMOTE | G6, G7, G12, G13 |
| `compact` | Deployed 15-input model: gender and age fairness without gender, with gender, and with group thresholds; how well the 15 inputs predict gender | G11 |
| `table2` | Protocols A and B with `previous_application.csv` instead of `bureau.csv` | G1, G10 |

## Notes on method

- Protocols A and B share the joined rows, preprocessing and model settings; only the split differs.
- Fairness under A and B is measured at an operating point that flags as many applicants as the training default rate, so both protocols flag the same share.
- Bootstrap intervals resample applicants, not rows, because rows of the same applicant are correlated.
- DeLong tests are used only for Protocol C, where every row is a different applicant.
