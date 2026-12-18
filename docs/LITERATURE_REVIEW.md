# Literature review: Home Credit Default Risk and data leakage

Search date: 10 December 2026. Sources: research papers only, from publisher sites (Springer, MDPI, Elsevier, PLOS, Nature), PubMed Central, DOAJ and arXiv. Kaggle write-ups, course projects and GitHub repositories are excluded. Each paper is marked as peer-reviewed or preprint; preprints are cited only where no peer-reviewed source covers the point. About 25 papers were read at abstract or full-text level. This is a structured scoping review, not yet a systematic review: there is no pre-registered protocol and one reviewer. The one-row-per-study table is in [`literature_review.csv`](literature_review.csv).

## Contents

1. [What ROC-AUC is realistic on Home Credit](#1-what-roc-auc-is-realistic-on-home-credit)
2. [What has been done on the dataset](#2-what-has-been-done-on-the-dataset)
3. [What has been done on data leakage](#3-what-has-been-done-on-data-leakage)
4. [Open gaps](#4-open-gaps)
5. [Recommendations for the code (in order)](#5-recommendations-for-the-code-in-order)
6. [What this means for the paper](#6-what-this-means-for-the-paper)
7. [References](#7-references)

---

## 1. What ROC-AUC is realistic on Home Credit

| Setting | ROC-AUC | Paper | Peer-reviewed? |
|---|---|---|---|
| Alternative data + knockoff feature selection | 0.794 | Hlongwane et al. 2024 (PLOS ONE) | Yes |
| GNN embeddings + LightGBM, all 7 tables | 0.782 (PR-AUC 0.281) | Yang & Vasistha 2026 | Preprint |
| LightGBM, all 7 tables | 0.769 (PR-AUC 0.254) | Yang & Vasistha 2026 | Preprint |
| XGBoost / LightGBM, application table | 0.761 | Ogunsusi et al. 2026 (WJARR) | Yes |
| Logistic regression / Random Forest / XGBoost, 3 tables | 0.71 – 0.74 | Putra & Rumini 2025 (JAIC) | Yes |
| Stacking ensemble + news sentiment (SMOTEENN on training data) | 0.832 | Jain et al. 2026 (Discover AI) | Yes; highest reported, details not checked |
| **This project, 2 tables, Protocol C (LightGBM)** | **0.764 (PR-AUC 0.259)** | `reports/metrics.json` | |
| **This project, leaky row split (Random Forest)** | **0.994** | `reports/leakage_check.json` | |

**Rule of thumb:** most published results on the original 8% default rate lie between about 0.71 and 0.79; the one higher value (0.832) adds external sentiment data and resampling and has not been checked in detail. ROC-AUC far above that range without extra data, or accuracy above about 95% with high recall, should be treated as a warning sign of leakage or of a rebalanced test set. One preprint reports accuracy, precision and recall all near 0.77 (Yang et al. 2025), a combination that is implausible at an 8% default rate.

---

## 2. What has been done on the dataset

### 2.1 Gradient boosting and feature engineering (most common)
- Boosted trees (LightGBM, XGBoost, CatBoost) are the standard and strongest single models (Yang & Vasistha 2026; Ogunsusi et al. 2026; Putra & Rumini 2025).
- Papers that use the auxiliary tables differ in how they combine them; only Yang & Vasistha (2026) state clearly that each applicant is one entity. Others describe a join without saying whether records were aggregated (Febriyanti & Izzalqurny 2023; Putra & Rumini 2025).
- Many lower-tier papers report accuracy near 92% with very low recall, i.e. the level of an always-"no default" rule (Dasril et al. 2023; Febriyanti & Izzalqurny 2023).

### 2.2 Deep tabular and foundation models
- Across credit-scoring benchmarks, deep learning has not consistently beaten gradient boosting (Gunnarsson et al. 2021, EJOR).
- Baesens et al. (2026) benchmark tabular foundation models (TabPFN, TabICL) on 14 PD datasets including Home Credit, with 5-fold CV. Foundation models rank well on average (TabPFN-3 mean AUC 0.764 across datasets) but are miscalibrated (TabPFN-3 under-predicts mean PD on all 14 datasets). Per-dataset Home Credit results are in their appendix.

### 2.3 Graph and relational models
- Yang & Vasistha (2026) build a heterogeneous graph of 31 million nodes from all seven tables. Standalone GNNs add little over LightGBM; GNN embeddings fed into LightGBM give the best score (0.782).
- Multi-view GCN (Neural Computing and Applications, 2024) uses Home Credit among three loan datasets.
- RelBench (NeurIPS 2024) standardises relational deep learning with temporal splits to prevent leakage; Home Credit is not one of its databases.

### 2.4 Class imbalance
- SMOTE, SMOTE-ENN and random undersampling are widely used. Better recent papers apply them to the training split only (Jain et al. 2026; Putra & Rumini 2025). Several papers do not say when resampling happened (Yang et al. 2025).
- Threshold tuning and class weights, as used in this project, are rarely compared with resampling on this dataset.

### 2.5 Explainability
- SHAP consistently finds the external credit scores (`EXT_SOURCE_3`, `EXT_SOURCE_2`) most influential, followed by credit amount, goods price, employment length and age (Yang et al. 2025). This matches this project's gain ranking.

### 2.6 Fairness
- Ying & Thomas (2024): removing gender from the model led to creditworthy women being denied 1–6% more often; group-specific thresholds (Subgroup Threshold Optimization) reduced the disparity.
- Yang & Vasistha (2026): fairness audit only for the GNN variants, not for tabular or hybrid models.
- Nayak (2026), on the 2024 Home Credit *Credit Risk Model Stability* data: fairness-constrained boosting lowers group gaps.

### 2.7 Privacy and federated learning
- Zhang, Tay & Baiz (2024) and FedVI (2026) use Home Credit to study federated learning and imbalance across clients.

### 2.8 LLMs, agents and multimodal data
- Jain et al. (2026) add news sentiment; gains are 0.1–0.4%, and the authors conclude structured attributes dominate.
- Ogunsusi et al. (2026) wrap XGBoost and LightGBM (ROC-AUC 0.761) in a multi-agent decision framework; adaptive thresholds raise default recall from 0.38 to 0.62 at a precision cost.

### 2.9 Temporal stability (second Home Credit dataset)
- Home Credit released *Credit Risk Model Stability* (Kaggle, 2024), with dated decisions (`WEEK_NUM`) and a metric that penalises AUC decay over time. Nayak (2026) and a 2026 monotone-features paper use time-consistent splits on it. This dataset also has one-to-many "depth" tables, so it is a second test bed for join leakage.

---

## 3. What has been done on data leakage

| Work | What it shows | Covers group / entity leakage? |
|---|---|---|
| Kaufman et al. 2012 | Formal definition and taxonomy | Conceptually |
| Kapoor & Narayanan 2023 (Patterns) | Leakage in 294 papers across 17 fields; correcting it removed apparent ML gains in civil-war prediction | Yes, as "non-independence" |
| Yagis et al. 2021 (Sci. Rep.) | Slice-level instead of patient-level split raised accuracy about 30% | Yes, medical imaging |
| Rosenblatt et al. 2024 (Nat. Commun.) | Repeated subjects and feature selection inflate most; other forms minor | Yes, neuroimaging |
| Hayat & Magnier 2025 (Mathematics) | SMOTE before split gives near-perfect fraud detection | No |
| Sharma 2026 (arXiv) | Controlled benchmark of 5 leakage types; target encoding +2.4, feature selection +1.9, exact duplicates +1.5 AUC points; scaling and imputation ≈ 0; random forests most affected by duplicates | **No: lists entity and temporal leakage as future work** |
| Roth 2026 (arXiv, 2,047 datasets) | Normalisation leakage ≈ 0; selection leakage largest; memorisation leakage grows with model capacity (largest for trees); naive CV confidence intervals reach only about 55% coverage | **Barely: group leakage tested on one dataset (≈ +0.01 AUC); "evidence is thin"; broader group testing is future work** |
| Hu et al. 2026 (mortgage), Mishra 2026 (ERP risk) | Temporal and group-aware splits; leakage-safe protocols lower previously inflated scores | Partly |
| PaMIR 2026 (19 credit datasets) | Leakage-audited credit benchmark with day-zero feature checks | No; **Home Credit excluded for licence / competition-rule reasons** |
| RelBench 2024 | Temporal splits for relational databases | Temporal only |
| Systematic reviews of credit scoring (2025) | 330 papers 2018–2024; lack of standard preprocessing and evaluation hinders comparison | Not measured |

**Position of this project:** the two most recent leakage benchmarks (Sharma 2026; Roth 2026) both name group / entity leakage as untested or thinly tested. Roth measured about +0.01 AUC on a single click dataset. This project measures +0.28 (Random Forest), +0.12 (XGBoost) and +0.06 (LightGBM) on real relational credit data, and a complete ranking reversal. This is the clearest gap the project can fill.

---

## 4. Open gaps

Status legend: **Open** = not found in the literature; **Partial** = done elsewhere but not for this setting; **Done here** = already in this repository.

| # | Gap | Raised by | Status | Doable with this code? |
|---|---|---|---|---|
| G1 | Group / entity leakage on real relational data, at scale | Sharma 2026; Roth 2026 | **Open** (one Home Credit result: this project) | Yes, extend `leakage_check.py` |
| G2 | Does leakage size grow with model capacity, in the group setting? | Roth 2026 (shown for duplicates only) | Partial | Yes: vary depth / leaves |
| G3 | Does leakage size grow with records per applicant (dose–response)? | Not raised | **Open** | Yes: bin test applicants by record count |
| G4 | Does leakage change model rankings and model selection? | Roth 2026 (metric choice flips rankings) | Partial; **ranking reversal shown here** | Yes: add more models and seeds |
| G5 | Does leakage distort explanations (SHAP) and fairness metrics? | Rosenblatt 2024 (model coefficients); Yang & Vasistha 2026 (fairness of tabular models open) | **Open** for credit | Yes |
| G6 | Repeated grouped cross-validation as a second leakage-free estimate (agreement with the single hold-out) | Roth 2026 (single splits under-cover) | Partial | Yes: `GroupKFold` with 5 folds × several seeds |
| G7 | Reliable confidence intervals (applicant-level bootstrap, repeated seeds, DeLong) | Roth 2026 (naive CIs under-cover) | Partial | Yes |
| G8 | Automated leakage detector for multi-table data | Sharma 2026 | **Open** | Yes: small function / CLI |
| G9 | How common leaky pipelines are in Home Credit papers | Systematic reviews 2025 (lack of standards) | Partial (pilot of 6 here) | Literature work, not code |
| G10 | Second relational credit dataset (generality) | Sharma 2026; PaMIR 2026 (temporal tracks) | Open | Yes, if licence allows: Home Credit *Credit Risk Model Stability* |
| G11 | Fairness of the compact deployed model; group thresholds | Ying & Thomas 2024 | Partial | Yes |
| G12 | Calibration of predicted default probabilities | Baesens et al. 2026; Nayak 2026 | Partial | Yes: reliability curve, Brier score |
| G13 | Threshold tuning vs class weights vs SMOTE (train-only) | Several | Partial | Yes |
| G14 | Licence: may Home Credit competition data be used for publication? | PaMIR 2026 excluded it | Unknown | Check Kaggle rules (no code) |

---

## 5. Recommendations for the code (in order)

Each item names the gap it closes and the file it touches. Items 1–4 are needed for a credible paper; 5–8 make it stronger.

1. **Repeated runs and honest uncertainty** (G7). Run every protocol with 5 seeds. Add an applicant-level bootstrap for ROC-AUC (resample applicants, not rows) and a paired DeLong test between models. New file: `credit_risk/stats.py`; called from `train.py` and `leakage_check.py`. Cost: about 1 hour of compute.
2. **Repeated grouped cross-validation** (G6). Besides the single hold-out split, run 5-fold `GroupKFold` (grouped by applicant) for Protocols B and C, repeated with several seeds, and confirm the hold-out numbers fall inside the cross-validation range. Reviewers accept this as the standard leakage-free estimate. Extends `leakage_check.py` and `train.py`.
3. **Mechanism: model capacity** (G2). Random Forest with `max_depth` 4, 8, 16, None and `min_samples_leaf` 1, 10, 100; LightGBM with `num_leaves` 15, 31, 127, 1023. Plot the leakage gap against capacity. Extends `leakage_check.py`.
4. **Mechanism: records per applicant** (G3). Under the row split, compute ROC-AUC separately for test applicants with 1, 2–5, 6–15 and more than 15 bureau records. Expect inflation to grow with record count. Extends `leakage_check.py`.
5. **More tables** (G1, G10). Repeat the row-vs-applicant comparison for `previous_application.csv` and `installments_payments.csv`, then build the all-tables aggregated pipeline (expected ROC-AUC about 0.78). Requires downloading the remaining Kaggle files.
6. **More models** (G4). Add logistic regression and CatBoost, so the ranking result covers five models.
7. **Leakage and explanations / fairness** (G5, G11). Compare SHAP feature rankings and equal-opportunity gaps (gender, age band) between the leaky and clean protocols; also audit the deployed 15-input model.
8. **Leakage detector** (G8). A function `check_group_overlap(train_ids, test_ids)` plus a quick "row split vs group split" diagnostic that any user can run on their own joined table. Ship it in `credit_risk/leakage_tools.py` with tests.

Not code, but do it before publishing: **check the Kaggle competition rules** for research use and publication (G14).

---

## 6. What this means for the paper

- The strongest framing is now: *"Group leakage in relational credit data: large, model-dependent, and able to reverse model selection."* It directly answers the future work of Sharma (2026) and Roth (2026).
- Items 1–4 above turn a single-run case study into a controlled study with repeated, grouped evaluation and a tested mechanism (model capacity and records per applicant).
- The Febriyanti & Izzalqurny replication becomes the motivating case rather than the main contribution.

---

## 7. References

Home Credit studies
- Baesens, B., Goethals, A., Lessmann, S., De Vos, S., Bravo, C., Martens, D., et al. (2026). Tabular foundation models for credit risk prediction. arXiv:2605.18147.
- Dasril, Y., Arisandy, Y., & Salahudin, S. N. (2023). Home credit default risk assessment using embedded feature selection and stacking ensemble technique. *Journal of Numerical Optimization and Technology Management*, 1(2).
- Febriyanti, A., & Izzalqurny, T. R. (2023). Predicting credit paying ability with machine learning algorithms. *Majalah Bisnis & IPTEK*, 16(1). doi:10.55208/bistek.v16i1.296
- Hlongwane, R., Ramaboa, K. K. K. M., & Mongwe, W. (2024). Enhancing credit scoring accuracy with a comprehensive evaluation of alternative data. *PLOS ONE*, 19(5), e0303566.
- Jain, Y. K., et al. (2026). Enhanced predictive modeling for financial risk assessment using hybrid AI (ML & DL) on structured and unstructured data. *Discover Artificial Intelligence*, 6, 643.
- Nayak, S. (2026). Calibrated credit intelligence. arXiv:2603.06733.
- Ogunsusi, K. L., Mezue, M. N., Ogunsusi, K. B., & Phillips, A. P. (2026). Trusted financial data for agentic commerce. *World Journal of Advanced Research and Reviews*, 31(01), 1317–1331. arXiv:2611.18651.
- Putra, H., & Rumini (2025). Comparative study of logistic regression, random forest, and XGBoost for bank loan approval classification. *Journal of Applied Informatics and Computing*, 9(5), 2822–2835.
- Yang, S., Huang, Z., Xiao, W., & Shen, X. (2025). Interpretable credit default prediction with ensemble learning and SHAP. arXiv:2505.20815.
- Yang, Y., & Vasistha, E. (2026). Relational graph modeling for credit default prediction. arXiv:2601.14633.
- Ying, C., & Thomas, S. W. (2024). Improving fairness in credit lending models using subgroup threshold optimization. arXiv:2403.10652.
- Zhang, S., Tay, J., & Baiz, P. (2024). The effects of data imbalance under a federated learning approach for credit risk forecasting. arXiv:2401.07234.
- FedVI (2026). Financial cross-domain federated learning with scarce overlapping samples. PubMed Central PMC13297766.
- Multi-view GCN for loan default risk prediction (2024). *Neural Computing and Applications*. doi:10.1007/s00521-024-09695-x.
- Montoya, A., Inversion, KirillOdintsov, & Kotek, M. (2018). Home Credit Default Risk [Dataset]. Kaggle. (cited as the data source only)
- Gunnarsson, B. R., vanden Broucke, S., Baesens, B., Óskarsdóttir, M., & Lemahieu, W. (2021). Deep learning for credit scoring: Do or don't? *European Journal of Operational Research*, 295(1), 292–305.

Leakage and evaluation methodology
- Hayat, K., & Magnier, B. (2025). Data leakage and deceptive performance. *Mathematics*, 13(16), 2563.
- Hu, X., Xu, T., Chen, Y., & Wang, S. (2026). Predicting mortgage default with machine learning: AutoML, class imbalance, and leakage control. arXiv:2602.00120.
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining. *ACM TKDD*, 6(4).
- Liashkov, M., et al. (2026). PaMIR: Open benchmark of public credit-default datasets. arXiv:2610.03259.
- Mishra, S. (2026). ERP-RiskBench: Leakage-safe ensemble learning for financial risk. arXiv:2603.06671.
- Robinson, J., et al. (2024). RelBench: A benchmark for deep learning on relational databases. NeurIPS Datasets & Benchmarks. arXiv:2407.20060.
- Rosenblatt, M., et al. (2024). Data leakage inflates prediction performance in connectome-based machine learning models. *Nature Communications*, 15, 1829.
- Roth, S. (2026). Which leakage types matter? A quantitative landscape across 2,047 benchmark datasets. arXiv:2604.04199.
- Sharma, A. (2026). Not all data leakage is equal: A controlled benchmark of evaluation inflation in tabular classification. arXiv:2611.18598.
- Yagis, E., et al. (2021). Effect of data leakage in brain MRI classification using 2D convolutional neural networks. *Scientific Reports*, 11, 22544.
