"""Cross-validated comparison: feature set x split strategy x model, per drug."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluate, features, models, splits
from .reference import GENE_DRUGS

log = logging.getLogger(__name__)


def cross_val_predict(X, y, fold_list, model_name, params):
    """Out-of-fold probabilities: every isolate scored by a model that never saw it."""
    oof = np.full(len(y), np.nan)
    for train_idx, test_idx in fold_list:
        if len(np.unique(y[train_idx])) < 2:
            continue
        clf = models.build(model_name, params).fit(X[train_idx], y[train_idx])
        oof[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
    return oof


def run(cfg) -> pd.DataFrame:
    raw_dir = Path(cfg["paths"]["raw"])
    cache_dir = Path(cfg["paths"]["cache"])
    gene = cfg["data"]["gene"]

    bundle = data.build(gene, raw_dir, cfg["data"]["fold_cutoff"],
                        force_download=cfg["data"].get("force_download", False))
    profile = bundle["profile"].to_numpy().astype(np.float32)
    label_frame = bundle["labels"]

    feature_sets: dict[str, np.ndarray] = {}
    if "onehot" in cfg["features"]["sets"]:
        feature_sets["onehot"] = profile
    if "esm2" in cfg["features"]["sets"]:
        feature_sets["esm2"] = features.esm2_embeddings(
            bundle["sequences"].tolist(),
            model_name=cfg["features"]["esm2_model"],
            batch_size=cfg["features"]["batch_size"],
            cache_dir=cache_dir,
        )
    if "onehot+esm2" in cfg["features"]["sets"]:
        if "esm2" not in feature_sets:
            feature_sets["esm2_tmp"] = features.esm2_embeddings(
                bundle["sequences"].tolist(), cfg["features"]["esm2_model"],
                cfg["features"]["batch_size"], cache_dir)
        emb = feature_sets.get("esm2", feature_sets.get("esm2_tmp"))
        feature_sets["onehot+esm2"] = np.hstack([profile, emb])
        feature_sets.pop("esm2_tmp", None)

    groups_all = splits.similarity_groups(
        bundle["profile"].to_numpy(), cfg["split"]["max_differences"])

    rows = []
    for drug in GENE_DRUGS[gene]:
        mask = label_frame[drug].notna().to_numpy()
        y = label_frame[drug].to_numpy()[mask].astype(int)
        if len(np.unique(y)) < 2:
            log.warning("%s: one class only, skipped", drug)
            continue
        groups = groups_all[mask]
        for strategy in cfg["split"]["strategies"]:
            fold_list = splits.folds(strategy, y, groups,
                                     cfg["split"]["n_splits"], cfg["split"]["seed"])
            for fname, matrix in feature_sets.items():
                X = matrix[mask]
                for model_name, params in cfg["models"].items():
                    oof = cross_val_predict(X, y, fold_list, model_name, params)
                    ok = ~np.isnan(oof)
                    point = evaluate.metrics(y[ok], oof[ok])
                    ci = evaluate.bootstrap_ci(y[ok], oof[ok], cfg["evaluation"]["bootstrap"],
                                               cfg["split"]["seed"])
                    row = {"drug": drug, "split": strategy, "features": fname,
                           "model": model_name, "n": int(ok.sum()),
                           "positives": int(y[ok].sum())}
                    for key, value in point.items():
                        row[key] = round(float(value), 4)
                        if key in ci:
                            row[f"{key}_lo"], row[f"{key}_hi"] = (round(ci[key][0], 4),
                                                                  round(ci[key][1], 4))
                    rows.append(row)
                    log.info("%-4s %-8s %-12s %-20s BA=%.3f AUC=%.3f",
                             drug, strategy, fname, model_name,
                             point["balanced_accuracy"], point["auc"])
    return pd.DataFrame(rows)
