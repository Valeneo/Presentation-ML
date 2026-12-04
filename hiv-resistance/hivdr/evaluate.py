"""Metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    call = (p >= threshold).astype(int)
    tp = int(((call == 1) & (y == 1)).sum())
    tn = int(((call == 0) & (y == 0)).sum())
    fp = int(((call == 1) & (y == 0)).sum())
    fn = int(((call == 0) & (y == 1)).sum())
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "brier": brier_score_loss(y, p),
    }


def bootstrap_ci(y, p, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) > 1:
            rows.append(metrics(y[idx], p[idx]))
    if not rows:
        return {}
    keys = rows[0].keys()
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        k: (
            float(np.nanpercentile([r[k] for r in rows], lo)),
            float(np.nanpercentile([r[k] for r in rows], hi)),
        )
        for k in keys
    }
