"""Enrichment statistics across selection rounds."""
from __future__ import annotations

import numpy as np
import pandas as pd

PSEUDO = 1.0


def cpm(counts: np.ndarray) -> np.ndarray:
    """Counts per million, computed per round (row)."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return counts / totals * 1e6


def enrichment_table(counts_pre: np.ndarray, counts_post: np.ndarray,
                     sequences: list[str]) -> pd.DataFrame:
    """Per-clone enrichment in the on-target and counter-selection arms.

    log2 enrichment is taken against round 0 of the same arm, so library skew
    present before selection does not count as enrichment.
    """
    pre, post = cpm(counts_pre), cpm(counts_post)
    n_rounds = pre.shape[0] - 1

    enr_pre = np.log2((pre[-1] + PSEUDO) / (pre[0] + PSEUDO))
    enr_post = np.log2((post[-1] + PSEUDO) / (post[0] + PSEUDO))

    traj = np.log2((pre[1:] + PSEUDO) / (pre[0] + PSEUDO))
    steps = np.diff(np.vstack([np.zeros(pre.shape[1]), traj]), axis=0)
    monotonic = (steps > 0).sum(axis=0) / n_rounds

    df = pd.DataFrame({
        "clone_id": [f"NB{i:05d}" for i in range(len(sequences))],
        "sequence": sequences,
        "count_r0": counts_pre[0],
        "count_final": counts_pre[-1],
        "cpm_final": pre[-1],
        "enrichment_pre": enr_pre,
        "enrichment_post": enr_post,
        "monotonic_fraction": monotonic,
    })
    for r in range(pre.shape[0]):
        df[f"cpm_round{r}"] = pre[r]
    df["specificity_index"] = specificity_index(enr_pre, enr_post)
    return df


def specificity_index(enr_pre: np.ndarray, enr_post: np.ndarray) -> np.ndarray:
    """On-target enrichment not explained by the counter-selection arm."""
    return np.asarray(enr_pre) - np.asarray(enr_post)
