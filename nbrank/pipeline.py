"""End-to-end pipeline: counts in, ranked candidates out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cluster import cluster_cdr3, cluster_sizes
from .enrichment import enrichment_table
from .features import sequence_features
from .ranking import rank_clones


def run(counts_pre: np.ndarray, counts_post: np.ndarray, sequences: list[str],
        min_final_count: int = 5, identity: float = 0.80) -> pd.DataFrame:
    """Rank clones from selection-round counts.

    Clones below `min_final_count` reads in the final round are dropped before
    clustering: they carry no usable enrichment signal and would dominate the
    cluster count.
    """
    enr = enrichment_table(counts_pre, counts_post, sequences)
    feats = sequence_features(sequences)
    table = pd.concat([enr, feats], axis=1)

    keep = table["count_final"] >= min_final_count
    table = table.loc[keep].reset_index(drop=True)
    if table.empty:
        raise ValueError("no clone passed the final-round count filter")

    assign, _ = cluster_cdr3(table["cdr3"].tolist(),
                             abundances=table["cpm_final"].to_numpy(),
                             identity=identity)
    table["cluster_id"] = assign
    table["cluster_size"] = cluster_sizes(assign)
    return rank_clones(table)


def evaluate(ranked: pd.DataFrame, truth: pd.Series, k: int = 50) -> dict:
    """Score the ranking against known labels (simulation only)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = truth.loc[ranked.index].to_numpy() if hasattr(truth, "loc") else np.asarray(truth)
    s = ranked["score"].to_numpy()
    y_top = y[:k]
    return {
        "n_candidates": len(ranked),
        "n_true_specific": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, s)), 3),
        "average_precision": round(float(average_precision_score(y, s)), 3),
        f"precision_at_{k}": round(float(y_top.mean()), 3),
        f"recall_at_{k}": round(float(y_top.sum() / max(y.sum(), 1)), 3),
        "median_score_true": round(float(np.median(s[y == 1])), 1) if y.sum() else None,
        "median_score_false": round(float(np.median(s[y == 0])), 1),
    }
