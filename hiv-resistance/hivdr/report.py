"""Summary tables and figures from the results CSV."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, TEAL, AMB, GREY, BG = "#12202B", "#0F766E", "#B45309", "#52646D", "#F7FAFA"


def headline(results: pd.DataFrame) -> pd.DataFrame:
    """Mean balanced accuracy over drugs, per split x features x model."""
    return (results.groupby(["split", "features", "model"])
            .agg(balanced_accuracy=("balanced_accuracy", "mean"),
                 auc=("auc", "mean"), brier=("brier", "mean"), drugs=("drug", "nunique"))
            .round(3).reset_index()
            .sort_values("balanced_accuracy", ascending=False))


def plot_split_gap(results: pd.DataFrame, out: Path, model: str, features: str) -> Path:
    sub = results[(results.model == model) & (results.features == features)]
    pivot = sub.pivot_table(index="drug", columns="split", values="balanced_accuracy")
    pivot = pivot.reindex(columns=[c for c in ("random", "grouped") if c in pivot.columns])
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=140)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    pivot.plot.bar(ax=ax, color=["#8FBFD6", "#C2410C"][: pivot.shape[1]],
                   edgecolor="white", width=0.78, legend=True)
    ax.axhline(0.5, ls="--", color=GREY, lw=1.4)
    ax.text(ax.get_xlim()[1], 0.505, " coin flip", va="bottom", ha="right", color=GREY, fontsize=11)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy", fontsize=13, color=INK)
    ax.set_xlabel("")
    ax.set_title(f"Random split vs sequence-similarity split\n{model}, {features} features",
                 fontsize=14, color=INK)
    ax.tick_params(colors=INK); plt.xticks(rotation=0)
    ax.legend(title="", frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(); fig.savefig(out, facecolor=BG); plt.close()
    return out


def plot_feature_gap(results: pd.DataFrame, out: Path, split: str, model: str) -> Path:
    sub = results[(results.split == split) & (results.model == model)]
    pivot = sub.pivot_table(index="drug", columns="features", values="balanced_accuracy")
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=140)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    pivot.plot.bar(ax=ax, color=[TEAL, AMB, "#8FBFD6"][: pivot.shape[1]],
                   edgecolor="white", width=0.78)
    ax.axhline(0.5, ls="--", color=GREY, lw=1.4)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy", fontsize=13, color=INK)
    ax.set_xlabel("")
    ax.set_title(f"Mutation features vs protein language model embeddings\n"
                 f"{split} split, {model}", fontsize=14, color=INK)
    ax.tick_params(colors=INK); plt.xticks(rotation=0)
    ax.legend(title="", frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(); fig.savefig(out, facecolor=BG); plt.close()
    return out
