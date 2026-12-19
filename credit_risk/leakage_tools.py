"""Small, reusable checks for group (entity) leakage in tables with several rows per entity.

Typical use on any joined table:

    from credit_risk.leakage_tools import overlap_report, expected_overlap
    overlap_report(train_ids, test_ids)          # how many test rows/entities were seen in training
    expected_overlap(rows_per_entity, 0.2)       # what a random row split will give before you run it
"""
import numpy as np
import pandas as pd


def overlap_report(train_groups, test_groups):
    """Share of test rows, and of test entities, whose entity also appears in the training set."""
    train_set = pd.unique(np.asarray(train_groups))
    test_groups = np.asarray(test_groups)
    seen_rows = np.isin(test_groups, train_set)
    test_entities = pd.unique(test_groups)
    seen_entities = np.isin(test_entities, train_set)
    return {
        "test_rows": int(len(test_groups)),
        "test_rows_seen_in_train": float(seen_rows.mean()) if len(test_groups) else 0.0,
        "test_entities": int(len(test_entities)),
        "test_entities_seen_in_train": float(seen_entities.mean()) if len(test_entities) else 0.0,
    }


def expected_overlap(rows_per_entity, test_fraction):
    """Expected share of test rows with at least one sibling row in training under a random row split.

    A test row of an entity with k rows has a sibling in training with probability about 1 - p**(k-1),
    where p is the test fraction. Entities with one row contribute nothing.
    """
    k = np.asarray(rows_per_entity, dtype=float)
    return float(np.sum(k * (1 - test_fraction ** (k - 1))) / np.sum(k))


def assert_no_group_overlap(train_groups, test_groups):
    """Raise if any entity appears on both sides of a split. Use it as a guard in pipelines and tests."""
    report = overlap_report(train_groups, test_groups)
    if report["test_rows_seen_in_train"] > 0:
        raise AssertionError(
            f"{report['test_rows_seen_in_train']:.1%} of test rows belong to entities that are also in training"
        )
    return report
