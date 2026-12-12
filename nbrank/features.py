"""Sequence-derived features for VHH / nanobody candidates.

Features are deliberately interpretable: every one can be read off the sequence
and explained to a reviewer. Nothing here is a learned embedding.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Kyte-Doolittle hydropathy.
KD = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,
      "H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,
      "T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}

# Developability liabilities routinely screened out before a binder is progressed.
LIABILITY_MOTIFS = {
    "deamidation_NG": r"NG",
    "isomerisation_DG": r"DG",
    "n_glycosylation": r"N[^P][ST]",
    "oxidation_prone_MW": r"M{2,}|W{2,}",
    "free_cysteine": r"C",
}

FR2_HALLMARK = re.compile(r"W[FY]RQ")   # VHH framework-2 hallmark
FR3_ANCHOR = "YYC"
FR4_ANCHOR = "WGQG"


def extract_cdr3(seq: str) -> str:
    """CDR3 between the framework-3 YYC anchor and the framework-4 WGQG anchor."""
    i = seq.rfind(FR3_ANCHOR)
    j = seq.rfind(FR4_ANCHOR)
    if i == -1 or j == -1 or j <= i + 3:
        return ""
    return seq[i + 3:j]


def gravy(seq: str) -> float:
    if not seq:
        return 0.0
    return float(np.mean([KD.get(a, 0.0) for a in seq]))


def net_charge(seq: str, ph: float = 7.4) -> float:
    pos = sum(seq.count(a) for a in "KR") + 0.1 * seq.count("H")
    neg = sum(seq.count(a) for a in "DE")
    return float(pos - neg)


def aromatic_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(seq.count(a) for a in "FWY") / len(seq)


def count_liabilities(cdr3: str) -> tuple[int, list[str]]:
    hits = []
    for name, pat in LIABILITY_MOTIFS.items():
        n = len(re.findall(pat, cdr3))
        if n:
            hits.append(f"{name}x{n}" if n > 1 else name)
    return len(hits), hits


def paratope_proxy(cdr3: str) -> float:
    """Stand-in for buried surface area at the interface.

    In the full pipeline this slot is filled by FreeSASA on a modelled complex.
    Here it is a sequence-only proxy so the repository runs without structures:
    long, aromatic, moderately hydrophobic CDR3 loops bury more surface.
    """
    if not cdr3:
        return 0.0
    length_term = min(len(cdr3), 24) / 24.0
    arom = aromatic_fraction(cdr3)
    hydro = (gravy(cdr3) + 4.5) / 9.0
    return float(100.0 * (0.5 * length_term + 0.3 * arom + 0.2 * hydro))


def sequence_features(sequences: list[str]) -> pd.DataFrame:
    rows = []
    for s in sequences:
        cdr3 = extract_cdr3(s)
        n_liab, liab = count_liabilities(cdr3)
        rows.append({
            "cdr3": cdr3,
            "cdr3_length": len(cdr3),
            "cdr3_gravy": round(gravy(cdr3), 3),
            "cdr3_charge": round(net_charge(cdr3), 2),
            "cdr3_aromatic_fraction": round(aromatic_fraction(cdr3), 3),
            "paratope_proxy": round(paratope_proxy(cdr3), 2),
            "n_liabilities": n_liab,
            "liabilities": ";".join(liab),
            "vhh_hallmark": bool(FR2_HALLMARK.search(s)),
        })
    return pd.DataFrame(rows)
