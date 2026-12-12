"""Greedy sequence-identity clustering of CDR3 regions.

Mirrors the linear-time clustering step (MMseqs2 linclust) used in the full
pipeline: sort by abundance, then assign each sequence to the first representative
within the identity threshold. Pure Python so the repository runs with no
external binaries.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _identity(a: str, b: str) -> float:
    """Identity over the shorter sequence, ungapped, length-penalised."""
    if not a or not b:
        return 0.0
    if abs(len(a) - len(b)) > 3:
        return 0.0
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / max(len(a), len(b))


def _kmers(s: str, k: int = 4) -> set[str]:
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def cluster_cdr3(cdr3s: list[str], abundances: np.ndarray | None = None,
                 identity: float = 0.80, k: int = 4):
    """Return (cluster_id per sequence, representative index per cluster).

    A k-mer prefilter keeps the comparison count manageable on large libraries.
    """
    n = len(cdr3s)
    if abundances is None:
        abundances = np.ones(n)
    order = np.argsort(-np.asarray(abundances, dtype=float))

    index: dict[str, list[int]] = defaultdict(list)
    reps: list[int] = []
    assign = np.full(n, -1, dtype=int)

    for i in order:
        seq = cdr3s[i]
        km = _kmers(seq, k)
        candidates: set[int] = set()
        for key in km:
            candidates.update(index[key])

        best, best_id = -1, 0.0
        for c in candidates:
            sim = _identity(seq, cdr3s[reps[c]])
            if sim > best_id:
                best, best_id = c, sim

        if best >= 0 and best_id >= identity:
            assign[i] = best
        else:
            assign[i] = len(reps)
            reps.append(i)
            for key in km:
                index[key].append(len(reps) - 1)
    return assign, reps


def cluster_sizes(assign: np.ndarray) -> np.ndarray:
    counts = np.bincount(assign)
    return counts[assign]
