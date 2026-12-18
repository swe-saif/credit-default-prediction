# Submission checklist (version 2)

Manuscript: *Duplicated Borrowers, Inflated Results: Join Leakage, Model Capacity and Model Selection in Credit Default Prediction*

## Done in version 2

- [x] Five seeds for the main comparison (Protocols A and B, five models) and for the corrected pipeline
- [x] Applicant-level bootstrap intervals; paired DeLong tests with Holm correction; 5-fold cross-validation
- [x] Mechanism: capacity sweep (Random Forest, LightGBM, XGBoost) and rows-per-applicant analysis
- [x] Two more models (logistic regression, CatBoost); ranking reversal measured with Kendall's tau
- [x] Leakage effect on attributions and on gender gaps; fairness of the deployed compact model
- [x] Calibration and imbalance strategies (threshold tuning, class weights, SMOTE on training data)
- [x] Every number, table and figure generated from the result files (`scripts/make_assets.py`)
- [x] Literature updated with the 2026 leakage benchmarks (Sharma; Roth) that name group leakage as open

## Must do before submitting

### 1. Placeholders
- [ ] Affiliation, corresponding e-mail and co-authors (e.g. supervisor) in both `main_*.tex` files
- [ ] Acknowledgments (or delete the section)
- [ ] AI-assistance statement, following the journal's policy

### 2. Journal format (Majalah Bisnis & IPTEK)
- [ ] Ask the editor whether a LaTeX-produced PDF is accepted; the journal's own template is Word
- [ ] Abstract ≤ 200 words: currently 198. Re-count if numbers change
- [ ] Keywords ≤ 5: currently 5
- [ ] Confirm APA 6 or APA 7 with the editor
- [ ] Recent references: check the share from the last five years still meets the journal's guidance
- [ ] Preprints (Sharma 2026, Roth 2026, Yang & Vasistha 2026, Yang et al. 2025, Ying & Thomas 2024, Hu 2026, Mishra 2026, Baesens 2026): cite journal versions if they have appeared

### 3. Data licence
- [ ] Check the Kaggle competition rules for research use and publication of results on the Home Credit data (one 2026 benchmark excluded the dataset for licence reasons). The repository does not redistribute the data.

### 4. Optional, strengthens the paper
- [ ] Second auxiliary table: download `previous_application.csv` and run `python -m credit_risk.study --only table2` (about 30 minutes), then add a short section
- [ ] Capacity sweep with more seeds: `python -m credit_risk.study --only capacity --capacity-seeds 0 1 42`
- [ ] Fill the "n.c." cells of the pilot-audit table by reading those papers in full

### 5. Final checks
- [ ] Read the PDF once on paper; spell-check
- [ ] Similarity check (Turnitin / iThenticate) if available
- [ ] After any re-run: `python scripts/make_assets.py ../reports`, rebuild, re-count the abstract
- [ ] Commit `paper/` and the study files; consider a Zenodo release for a code DOI
