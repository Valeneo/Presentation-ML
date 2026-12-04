"""Train/test splits: the random one that leaks, and the grouped one that does not.

HIVdb holds many near-identical isolates. A random split puts near-duplicates on both
sides, so the test set is not new sequence. Clustering near-duplicates into groups and
splitting whole groups removes that.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.model_selection import GroupKFold, StratifiedKFold

log = logging.getLogger(__name__)


def similarity_groups(profile: np.ndarray, max_differences: int = 2) -> np.ndarray:
    """Single-linkage clusters of isolates differing at <= max_differences mutations."""
    distances = pdist(profile.astype(np.int8), metric="hamming") * profile.shape[1]
    groups = fcluster(linkage(distances, method="single"), t=max_differences, criterion="distance")
    log.info(
        "%d isolates -> %d similarity groups (largest %d) at <= %d differences",
        len(groups), len(set(groups)), np.bincount(groups).max(), max_differences,
    )
    return groups


def folds(strategy: str, y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int):
    """Yield (train_idx, test_idx) for 'random' or 'grouped'."""
    if strategy == "random":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(y, y))
    if strategy == "grouped":
        usable = min(n_splits, len(set(groups)))
        return list(GroupKFold(n_splits=usable).split(y, y, groups))
    raise ValueError(f"unknown split strategy {strategy!r}")
