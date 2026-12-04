"""Classifiers. Add one by adding an entry to REGISTRY."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REGISTRY = {
    "logistic_regression": lambda p: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=4000, **p)
    ),
    "random_forest": lambda p: RandomForestClassifier(n_jobs=-1, random_state=0, **p),
    "gradient_boosting": lambda p: HistGradientBoostingClassifier(random_state=0, **p),
    "mlp": lambda p: make_pipeline(
        StandardScaler(), MLPClassifier(random_state=0, max_iter=600, **p)
    ),
}


def build(name: str, params: dict | None = None):
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](params or {})
