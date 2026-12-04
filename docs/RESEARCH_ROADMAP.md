# Research roadmap: open problems and future work

This document records the research directions that follow from this project. Each one comes from a result already in this repository, and each is checked against the published work on the Home Credit Default Risk dataset (search done in November 2026; see [Novelty check](#novelty-check)).

Status: **proposed**. Nothing below is implemented yet unless it is marked as already available.

## Contents

1. [Starting point: what this repository already shows](#starting-point-what-this-repository-already-shows)
2. [Direction 1 (main): join leakage in multi-table credit data](#direction-1-main-join-leakage-in-multi-table-credit-data)
3. [Direction 2: does leakage also distort fairness and explanations?](#direction-2-does-leakage-also-distort-fairness-and-explanations)
4. [Direction 3: fairness check of the deployed model](#direction-3-fairness-check-of-the-deployed-model)
5. [Other future work](#other-future-work)
6. [Novelty check](#novelty-check)
7. [References](#references)

---

## Starting point: what this repository already shows

| Finding | Evidence |
|---|---|
| Joining every bureau record onto its application gives 1,509,345 rows for 307,511 applicants (up to 116 copies of one applicant) | [`credit_risk/leakage_check.py`](../credit_risk/leakage_check.py), [`reports/leakage_check.json`](../reports/leakage_check.json) |
| With a row-level split, 93.5% of test rows belong to applicants who also have rows in training | same |
| Splitting by applicant instead (`GroupShuffleSplit`) drops Random Forest ROC-AUC from 0.994 to 0.712; LightGBM 0.812 → 0.757; XGBoost 0.860 → 0.745 | same, [`reports/figures/leakage_check.png`](../reports/figures/leakage_check.png) |
| **Leakage reverses the model ranking.** Leaky: Random Forest > XGBoost > LightGBM. Honest (one row per applicant): LightGBM 0.764 > XGBoost 0.751 > Random Forest 0.710 | [`reports/metrics.json`](../reports/metrics.json) |
| The source paper's metrics contain errors (AUC from 0/1 labels, wrong F1 column, identical confusion matrices for two models) | [README: Comparison with the paper](../README.md#comparison-with-the-paper) |

---

## Direction 1 (main): join leakage in multi-table credit data

### Problem

Multi-table credit datasets such as Home Credit link one applicant to many records: bureau loans, previous applications, instalment payments. A common pipeline joins these tables row by row and then splits the rows at random. Copies of the same person then sit in both the training and the test set, and the reported scores measure memorisation rather than prediction.

Existing leakage studies in finance and elsewhere look at single-table data and at leakage from resampling (SMOTE) or scaling before the split. Leakage caused by a **one-to-many join followed by a row-level split** has not, as far as we found, been measured on Home Credit or on any other multi-table credit dataset.

### Research questions

| ID | Question | Method |
|---|---|---|
| RQ1 | How common are leaky pipelines in published Home Credit studies? | Systematic review of 30–50 papers; classify each pipeline (join level, split level, when preprocessing and resampling are fitted, how AUC is computed) |
| RQ2 | How much does join leakage inflate each metric, and does inflation grow with the number of copies per applicant? | Row split vs applicant split; bin test applicants by bureau-record count and compare scores per bin |
| RQ3 | Why does Random Forest gain the most? | Hypothesis: fully grown trees memorise individuals. Vary `max_depth` (5, 10, 20, None) and `min_samples_leaf`; measure the gap between the two splits at each setting |
| RQ4 | Does the same happen with the other one-to-many tables? | Repeat with `previous_application.csv` and `installments_payments.csv` |
| RQ5 | Does leakage change which model is chosen and which features look important? | Compare model rankings and gain / SHAP feature rankings under both splits |

### Hypotheses

- **H1:** Row-level splits after a one-to-many join inflate ROC-AUC for every model, and inflation increases with copies per applicant.
- **H2:** Inflation is largest for low-bias, high-variance models (deep trees) and shrinks as tree depth is limited.
- **H3:** Leakage changes the model ranking, so leaky studies can recommend the wrong model.

### Method

- Same data, models and preprocessing for both arms; only the split changes (controlled experiment, as in `leakage_check.py`).
- Repeat every experiment with at least 5 random seeds; report mean and 95% confidence interval.
- Test differences in ROC-AUC with the DeLong test.
- Keep the test set untouched by any fitting step (imputation, encoding, resampling, threshold choice).

### Tasks

Already available:

- [x] Row-split vs applicant-split experiment on the bureau join (`credit_risk/leakage_check.py`)
- [x] Leakage-free pipeline: per-applicant aggregation, split first, preprocessing inside a `Pipeline` (`credit_risk/train.py`)
- [x] Case study: audit of Febriyanti & Izzalqurny (2023) (README)

To do:

- [ ] RQ1: build a literature table (`docs/literature_review.csv`) with one row per paper and the pipeline columns above
- [ ] RQ2: inflation by number of bureau records per applicant
- [ ] RQ3: tree-depth experiment for Random Forest (and `num_leaves` for LightGBM)
- [ ] RQ4: repeat with `previous_application` and `installments_payments`
- [ ] RQ5: model and feature ranking under both splits
- [ ] Multiple seeds, confidence intervals, DeLong tests
- [ ] Short evaluation checklist for multi-table credit data (see below)
- [ ] Package the leakage check as a reusable function: input a table, an ID column and a model; output the row-split vs group-split gap

### Planned output: evaluation checklist for multi-table credit data

1. Aggregate child tables to one row per applicant, **or** split with groups (`GroupKFold`, `GroupShuffleSplit`) on the applicant ID.
2. Split before fitting anything; keep imputation, encoding, scaling and resampling inside a pipeline fitted on training data only.
3. Choose decision thresholds on a validation set, never on the test set.
4. Report ROC-AUC and PR-AUC from predicted probabilities, not from 0/1 labels.
5. Report the always-majority baseline next to accuracy.
6. Check how many test applicants also appear in training; it should be 0%.

### Working title

*Duplicated Borrowers, Inflated Results: Join Leakage in Multi-Table Credit Default Prediction*

---

## Direction 2: does leakage also distort fairness and explanations?

### Problem

If a leaky split inflates accuracy, it may also change fairness gaps between groups and the features that explanations (SHAP) highlight. A fairness or interpretability audit run on a leaky test set could then reach the wrong conclusion. Leakage studies so far report only accuracy-type metrics, and fairness studies on Home Credit assume the evaluation is already sound; we found no work that connects the two.

### Research questions

- **RQ6:** Do group fairness metrics (equal opportunity difference, demographic parity difference, by gender and by age band) differ between the row split and the applicant split?
- **RQ7:** Do SHAP feature rankings differ between the two splits?

### Tasks

- [ ] Add fairness metrics to `credit_risk/evaluate.py` (computed at the validation-chosen threshold)
- [ ] Compute SHAP values for each model under both splits
- [ ] Compare fairness gaps and top-15 feature lists between the splits

Can be published as a section of the Direction 1 paper.

---

## Direction 3: fairness check of the deployed model

### Problem

The deployed 15-input model ([`credit_risk/export_model.py`](../credit_risk/export_model.py)) leaves out `CODE_GENDER` because gender is a protected attribute. Leaving a feature out is not the same as being fair: Ying & Thomas (2024) report on Home Credit that excluding gender led to creditworthy women being denied 1–6% more often. Other inputs (for example age or employment length) may act as proxies.

This is a validation of this project's own model rather than a new research problem, because threshold-based fairness methods for Home Credit already exist.

### Tasks

- [ ] Equal opportunity and demographic parity gaps by gender and age band at the deployed threshold (0.14)
- [ ] Compare three versions: gender excluded (current), gender included, gender excluded with group-specific thresholds
- [ ] Check which of the 15 inputs correlate most with gender (proxy check)
- [ ] Probability calibration check (reliability curve, Brier score)
- [ ] Record the results in `reports/fairness.json` and summarise them in the README

---

## Other future work

| Item | Notes |
|---|---|
| Use all 7 Home Credit tables | This project uses 2; published LightGBM results using all tables reach ROC-AUC ≈ 0.77 |
| Hyperparameter tuning with cross-validation | Kept at the paper's defaults on purpose, for comparability |
| Cost-based threshold | Replace best-F1 with the real cost of a missed defaulter vs a rejected good applicant |
| Compare imbalance strategies | Threshold tuning (current) vs class weights vs SMOTE on the training split only |
| Explanations in the application | Return the top SHAP contributions with each `/predict` response |
| Time-based validation | Not possible on this dataset (no application dates); the later Home Credit *Credit Risk Model Stability* dataset has decision dates |
| Public prediction demo | Host the Flask API behind HTTPS; GitHub Pages serves only the static form |

---

## Novelty check

| Topic | Already published? | Gap this project addresses |
|---|---|---|
| Leakage from SMOTE or scaling before the split | Yes: credit card fraud (Hayat & Magnier, 2025), medical datasets | Those are single-table; none study join-and-duplicate leakage |
| Leakage-controlled credit benchmarks | Yes, preprint (2026) on German Credit, Taiwan Default, Lending Club | Home Credit and multi-table join leakage not covered |
| Fairness via decision thresholds on Home Credit | Yes: Subgroup Threshold Optimization (Ying & Thomas, 2024) | Not combined with leakage (Direction 2) |
| Fairness audit of tabular and hybrid models at operating thresholds | Listed as open by Yang & Vasistha (2026) | Direction 3 covers the tabular case for this model |
| Join leakage on Home Credit, ranking reversal | Not found | Direction 1 |

The check used web search, not Scopus or IEEE Xplore. Before claiming novelty, search Google Scholar for "Home Credit" combined with "leakage", "GroupKFold" and "applicant-level split"; that search is also the first step of RQ1.

---

## References

- Febriyanti, A., & Izzalqurny, T. R. (2023). Predicting Credit Paying Ability With Machine Learning Algorithms. *Majalah Bisnis & IPTEK*. https://jurnal.stiepas.ac.id/index.php/bistek/article/view/296
- Hayat, K., & Magnier, B. (2025). Data Leakage and Deceptive Performance: A Critical Examination of Credit Card Fraud Detection Methodologies. *Mathematics*, 13(16), 2563. https://www.mdpi.com/2227-7390/13/16/2563
- Ying, C., & Thomas, S. W. (2024). Improving Fairness in Credit Lending Models using Subgroup Threshold Optimization. arXiv:2403.10652. https://arxiv.org/abs/2403.10652
- Yang, Y., & Vasistha, E. (2026). Relational Graph Modeling for Credit Default Prediction: Heterogeneous GNNs and Hybrid Ensemble Learning. arXiv:2601.14633. https://arxiv.org/abs/2601.14633
- Yang, S., Huang, Z., Xiao, W., & Shen, X. (2025). Interpretable Credit Default Prediction with Ensemble Learning and SHAP. arXiv:2505.20815. https://arxiv.org/abs/2505.20815
- Jain, Y. K., et al. (2026). Enhanced predictive modeling for financial risk assessment using hybrid AI (ML & DL) on structured and unstructured data. *Discover Artificial Intelligence*, 6, 643. https://link.springer.com/article/10.1007/s44163-026-01326-9
- Hlongwane, R., Ramaboa, K. K. K. M., & Mongwe, W. (2024). Enhancing credit scoring accuracy with a comprehensive evaluation of alternative data. *PLOS ONE*, 19(5), e0303566. https://doi.org/10.1371/journal.pone.0303566
- AI-Driven Credit-Risk Stratification for Banking: A Leakage-Controlled Ordinal Benchmark (2026, preprint). https://www.preprints.org/manuscript/202607.1600
- Nayak, S. (2026). Calibrated Credit Intelligence: Shift-Robust and Fair Risk Scoring with Bayesian Uncertainty and Gradient Boosting. arXiv:2603.06733. https://arxiv.org/abs/2603.06733
