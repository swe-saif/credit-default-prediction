# Dataset: Home Credit Default Risk (sample)

**Source:** Home Credit Default Risk competition, Kaggle (2018): <https://www.kaggle.com/c/home-credit-default-risk/data>.
The data are anonymised loan applications; `TARGET = 1` means the client had payment difficulties
(more than X days late on at least one of the first Y instalments), `0` means all other cases.

The full files are too large for GitHub (`application_train.csv` 166 MB, `bureau.csv` 170 MB), so this folder
holds a reproducible sample made by [`make_sample.py`](make_sample.py). To rebuild it, download the two CSVs from
Kaggle into the project root and run `python dataset/make_sample.py`. The research experiments
(`credit_risk/`) need the full files; the sample is for inspection, the web app and quick tests.

Kaggle competition data are shared under the competition's rules; the sample is included only so the
coursework can be reproduced. Check those rules before reusing it elsewhere.

## Files

| File | Rows | Columns | What it is |
|---|---|---|---|
| `application_train_sample.csv` | 5,000 applicants | 122 | Rows copied unchanged from `application_train.csv`. Drawn within each TARGET class from the 20% test split the models hold out (seed 42), so the default rate stays 8.08% (full data: 8.07%) and no sampled applicant was used for training. |
| `bureau_sample.csv` | 24,039 records | 17 | Every Credit Bureau record of those applicants, copied unchanged from `bureau.csv`. 4,321 of the 5,000 applicants have at least one record. |
| `applicants_catalog.csv` | 200 applicants | 17 | 200 of the sampled applicants (default rate 8.0%) with the 15 inputs of the deployed model and TARGET. Loaded by the PHP backend as its applicant catalog. |
| `make_sample.py` | | | Script that builds the three files above from the full Kaggle CSVs. |

## Keys and target

| Column | Type | Meaning |
|---|---|---|
| `SK_ID_CURR` | integer | Applicant (loan application) ID. One row per applicant in the application file; 0 to many rows per applicant in the bureau file. |
| `SK_ID_BUREAU` | integer | ID of one Credit Bureau record (bureau file only). |
| `TARGET` | 0 / 1 | 1 = payment difficulties (default), 0 = repaid. Application file only. |

## Model inputs (`applicants_catalog.csv`)

The deployed model uses the 15 most important inputs of the full 186-input LightGBM model (gender left out as a
protected attribute). The five `BUREAU_*` inputs are per-applicant summaries of the bureau records, computed by
`credit_risk/data.py` **before** any split, so each applicant stays one row (this avoids the join leakage studied in
the paper). Blank = missing; the model's pipeline imputes it as in training.

| Column | Type | Meaning | Missing in catalog |
|---|---|---|---|
| `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | 0–1 | Normalised scores from external data sources | 57%, 0%, 21% |
| `DAYS_BIRTH` | days, negative | Age in days relative to the application (−12,000 ≈ 33 years) | 0% |
| `DAYS_EMPLOYED` | days, negative | Days employed before the application; 365243 is a placeholder for "not employed" | 0% |
| `DAYS_ID_PUBLISH` | days, negative | Days since the client last changed the identity document | 0% |
| `AMT_CREDIT` | currency | Credit amount of the loan | 0% |
| `AMT_GOODS_PRICE` | currency | Price of the goods the loan pays for | 0% |
| `AMT_ANNUITY` | currency | Loan annuity (regular payment) | 0% |
| `NAME_EDUCATION_TYPE` | category | Highest education level | 0% |
| `OWN_CAR_AGE` | years | Age of the client's car (blank = no car) | 71% |
| `BUREAU_DAYS_CREDIT_MAX` | days, negative | Most recent bureau credit: days before the application it was opened | 17% |
| `BUREAU_DAYS_CREDIT_ENDDATE_MAX` | days | Latest remaining duration of a bureau credit | 18% |
| `BUREAU_AMT_CREDIT_SUM_DEBT_MEAN` | currency | Average current debt per bureau credit | 21% |
| `BUREAU_AMT_CREDIT_MAX_OVERDUE_SUM` | currency | Sum over bureau credits of the maximum amount ever overdue | 17% |

A missing `BUREAU_*` value means the applicant has no bureau record (or the field is empty on all of them).

## Bureau file columns (`bureau_sample.csv`)

| Column | Meaning |
|---|---|
| `CREDIT_ACTIVE` | Status of the credit (Active, Closed, Sold, Bad debt) |
| `CREDIT_CURRENCY` | Recoded currency of the credit |
| `DAYS_CREDIT` | Days before the application that the client applied for this bureau credit |
| `CREDIT_DAY_OVERDUE` | Days past due at the time of the application |
| `DAYS_CREDIT_ENDDATE` | Remaining duration of the credit (days) at the time of the application |
| `DAYS_ENDDATE_FACT` | Days since the credit ended (closed credits only) |
| `AMT_CREDIT_MAX_OVERDUE` | Maximum amount overdue on the credit so far |
| `CNT_CREDIT_PROLONG` | Number of times the credit was prolonged |
| `AMT_CREDIT_SUM`, `AMT_CREDIT_SUM_DEBT`, `AMT_CREDIT_SUM_LIMIT`, `AMT_CREDIT_SUM_OVERDUE` | Credit amount, current debt, credit limit and amount overdue |
| `CREDIT_TYPE` | Type of credit (Consumer credit, Credit card, Car loan, …) |
| `DAYS_CREDIT_UPDATE` | Days before the application that the bureau record was last updated |
| `AMT_ANNUITY` | Annuity of the bureau credit |

The other 120 application columns (income, family, housing, documents, region ratings, enquiry counts, etc.) are
described in `HomeCredit_columns_description.csv` on the Kaggle data page.

## Preprocessing used by the research and the app

1. Aggregate `bureau.csv` per applicant (mean/max/min of numeric columns, sum of amounts, counts of categories) —
   `credit_risk/data.py: aggregate_bureau`.
2. Left-join the summary onto the applications: exactly one row per applicant (186 inputs) —
   `build_applicant_table`.
3. Split 80/20 by applicant, stratified by TARGET (seed 42); 20% of the training part is the validation set used to
   choose the decision threshold.
4. Inside a scikit-learn pipeline fitted on the training part only (`credit_risk/features.py`): add a 0/1 flag for
   `DAYS_EMPLOYED = 365243` and treat that value as missing, fill missing numbers with the training mean, fill missing
   text with `Data_Not_Available`, and encode categories as integers (unseen categories become −1).
