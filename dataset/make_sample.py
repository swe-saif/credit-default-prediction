"""Build the small dataset files that are committed to GitHub from the full Kaggle CSVs.

The full Home Credit files are too large for the repository (application_train.csv 166 MB, bureau.csv 170 MB),
so the repository keeps a documented, reproducible sample instead:

  dataset/application_train_sample.csv  5,000 applicants (all 122 columns, rows copied byte-for-byte), drawn
                                        within each TARGET class from the 20% TEST split that the research and
                                        deployed models hold out (same split as credit_risk/train.py and
                                        export_model.py), so no sampled applicant was used to train the models
  dataset/bureau_sample.csv             every credit-bureau record of those 5,000 applicants (copied byte-for-byte)
  dataset/applicants_catalog.csv        200 of those applicants with the 15 model inputs (bureau inputs aggregated
                                        per applicant exactly as in training) and TARGET; the PHP backend loads
                                        this file as its applicant catalog

Run from the project root, with the full CSVs in the root (or CREDIT_DATA_DIR pointing at them):
    python dataset/make_sample.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from credit_risk import config, data  # noqa: E402
from credit_risk.export_model import DEPLOY_FEATURES  # noqa: E402

OUT = Path(__file__).resolve().parent
SAMPLE_APPLICATION = OUT / "application_train_sample.csv"
SAMPLE_BUREAU = OUT / "bureau_sample.csv"
CATALOG = OUT / "applicants_catalog.csv"


def stratified_sample(frame, size, seed):
    """Take about `size` rows while keeping the default rate of `frame` (8.07% in the full data)."""
    return frame.groupby(config.TARGET, group_keys=False).sample(frac=size / len(frame), random_state=seed)


def sample_positions(targets, size, seed):
    """Row positions (0-based, file order) of the sampled applicants.

    The test split depends only on the number of rows, the TARGET column and the seed, so it is the same split
    that train.py and export_model.py make on the full applicant table.
    """
    positions = np.arange(len(targets))
    _, test_positions = train_test_split(
        positions, test_size=config.TEST_SIZE, stratify=targets, random_state=config.RANDOM_STATE
    )
    test = pd.DataFrame({config.TARGET: np.asarray(targets)[test_positions]}, index=test_positions)
    return np.sort(stratified_sample(test, size, seed).index.to_numpy())


def copy_rows(source, target, keep_line):
    """Copy the header and every data line for which keep_line(index, line) is true, unchanged."""
    kept = 0
    with open(source, encoding="utf-8", newline="") as src, open(target, "w", encoding="utf-8", newline="") as dst:
        dst.write(src.readline())
        for index, line in enumerate(src):
            if keep_line(index, line):
                dst.write(line)
                kept += 1
    return kept


def build_catalog(application_sample, bureau_sample, size, seed):
    """One row per applicant with the 15 model inputs, bureau records aggregated per applicant (no join leakage)."""
    table = data.build_applicant_table(application_sample, bureau_sample)
    columns = [config.ID_COL, config.TARGET, *DEPLOY_FEATURES]
    return stratified_sample(table[columns], size, seed).sort_values(config.ID_COL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--applicants", type=int, default=5000, help="applicants in the raw sample")
    parser.add_argument("--catalog", type=int, default=200, help="applicants in the PHP catalog")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    targets = pd.read_csv(config.APPLICATION_FILE, usecols=[config.ID_COL, config.TARGET])
    keep = set(sample_positions(targets[config.TARGET], args.applicants, args.seed).tolist())
    keep_ids = set(targets[config.ID_COL].iloc[sorted(keep)].astype(str))

    n_app = copy_rows(config.APPLICATION_FILE, SAMPLE_APPLICATION, lambda i, line: i in keep)
    n_bureau = copy_rows(config.BUREAU_FILE, SAMPLE_BUREAU, lambda i, line: line.split(",", 1)[0] in keep_ids)

    catalog = build_catalog(pd.read_csv(SAMPLE_APPLICATION), pd.read_csv(SAMPLE_BUREAU), args.catalog, args.seed)
    catalog.to_csv(CATALOG, index=False)

    print(f"{SAMPLE_APPLICATION.name}: {n_app} applicants")
    print(f"{SAMPLE_BUREAU.name}: {n_bureau} bureau records")
    print(f"{CATALOG.name}: {len(catalog)} applicants, default rate {catalog[config.TARGET].mean():.2%}")


if __name__ == "__main__":
    main()
