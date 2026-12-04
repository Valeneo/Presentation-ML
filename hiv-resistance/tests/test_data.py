"""Tests that do not need the network run anywhere; the rest need the dataset cached."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hivdr import data, evaluate, models, splits
from hivdr.reference import CONSENSUS_B_PROTEASE, validate_reference

RAW = Path("data/raw")
HAVE_DATA = (RAW / "PI_DataSet.txt").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run `make data` first")


def test_reference_length():
    assert len(CONSENSUS_B_PROTEASE) == 99


def test_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert evaluate.metrics(y, np.array([0.0, 0.1, 0.9, 1.0]))["balanced_accuracy"] == 1.0
    worst = evaluate.metrics(y, np.array([1.0, 1.0, 0.0, 0.0]))
    assert worst["balanced_accuracy"] == 0.0


def test_model_registry_builds():
    for name in models.REGISTRY:
        assert models.build(name) is not None
    with pytest.raises(KeyError):
        models.build("not_a_model")


def test_grouped_split_keeps_duplicates_together():
    profile = np.array([[1, 0, 0]] * 4 + [[0, 1, 1]] * 4, dtype=np.int8)
    groups = splits.similarity_groups(profile, max_differences=0)
    assert len(set(groups)) == 2
    y = np.array([0, 1] * 4)
    for train, test in splits.folds("grouped", y, groups, 2, 0):
        assert not (set(groups[train]) & set(groups[test]))


@needs_data
def test_reference_matches_the_published_data():
    frame = pd.read_csv(RAW / "PI_DataSet.txt", sep="\t")
    report = validate_reference(frame, "PI")
    assert report["violations"] == 0, report["offending_positions"]
    assert report["single_letter_entries"] > 10_000


@needs_data
def test_build_shapes():
    bundle = data.build("PI", RAW, 3.0)
    n = len(bundle["frame"])
    assert bundle["sequences"].str.len().eq(99).all()
    assert bundle["profile"].shape[0] == n
    assert bundle["labels"].shape == (n, 8)
    values = bundle["labels"].to_numpy().ravel()
    assert set(np.unique(values[~np.isnan(values)])) <= {0.0, 1.0}
