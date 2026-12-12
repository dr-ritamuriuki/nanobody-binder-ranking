"""Transparent, rule-based ranking of candidate binders.

Each rule contributes a fixed number of points and records why it fired, so any
score can be taken apart and argued with. That is the point: a reviewer can
disagree with a weight without having to trust a model.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Rule:
    name: str
    points: int
    reason: str
    test: Callable[[pd.Series], bool]


# A clone that simply disappears from the counter-selection arm also shows a
# large raw specificity index, so the two specificity rules are gated on real
# on-target enrichment. Without that guard, dropout scores as selectivity.
ENRICHED = 3.0

RULES: tuple[Rule, ...] = (
    Rule("enriched_on_target", 20, "enriched on the pre-fusion arm (log2 >= 3)",
         lambda r: r["enrichment_pre"] >= ENRICHED),
    Rule("strongly_enriched", 8, "strongly enriched on the pre-fusion arm (log2 >= 5)",
         lambda r: r["enrichment_pre"] >= 5.0),
    Rule("state_specific", 26, "enriched on target and specificity index >= 4",
         lambda r: r["enrichment_pre"] >= ENRICHED and r["specificity_index"] >= 4.0),
    Rule("off_target_clean", 10, "enriched on target with no gain on the post-fusion arm",
         lambda r: r["enrichment_pre"] >= ENRICHED and r["enrichment_post"] <= 0.5),
    Rule("rising", 10, "abundance rose in most selection rounds",
         lambda r: r["monotonic_fraction"] >= 0.75),
    Rule("cluster_support", 8, "clonal family of three or more relatives",
         lambda r: r["cluster_size"] >= 3),
    Rule("abundant", 6, "final abundance above 500 CPM",
         lambda r: r["cpm_final"] >= 500.0),
    Rule("cdr3_in_range", 4, "CDR3 length between 12 and 22 residues",
         lambda r: 12 <= r["cdr3_length"] <= 22),
    Rule("buried_surface", 4, "paratope proxy in the top band",
         lambda r: r["paratope_proxy"] >= 55.0),
    Rule("vhh_hallmark", 2, "VHH framework-2 hallmark present",
         lambda r: bool(r["vhh_hallmark"])),
)

# Penalties. A clone that gains ground on the counter-target is a red flag
# whatever else it does, and developability liabilities cost a clone its place.
PENALTIES: tuple[Rule, ...] = (
    Rule("off_target_enriched", 16, "also enriched on the post-fusion arm (log2 >= 2)",
         lambda r: r["enrichment_post"] >= 2.0),
)
LIABILITY_PENALTY = 7
MAX_POINTS = sum(r.points for r in RULES)


def score_row(row: pd.Series) -> tuple[float, list[str], list[str]]:
    score, passed, failed = 0, [], []
    for rule in RULES:
        try:
            ok = bool(rule.test(row))
        except (KeyError, TypeError):
            ok = False
        if ok:
            score += rule.points
            passed.append(rule.reason)
        else:
            failed.append(rule.reason)
    penalty = LIABILITY_PENALTY * int(row.get("n_liabilities", 0) or 0)
    if penalty:
        failed.append(f"developability liabilities: {row.get('liabilities','')}")
    for rule in PENALTIES:
        try:
            if bool(rule.test(row)):
                penalty += rule.points
                failed.append(rule.reason)
        except (KeyError, TypeError):
            pass
    return max(0.0, min(100.0, score - penalty)), passed, failed


def rank_clones(table: pd.DataFrame) -> pd.DataFrame:
    """Add score, rank and a written explanation to the merged feature table."""
    scores, why, why_not = [], [], []
    for _, row in table.iterrows():
        s, p, f = score_row(row)
        scores.append(s)
        why.append(" | ".join(p))
        why_not.append(" | ".join(f))
    out = table.copy()
    out["score"] = scores
    out["passed_rules"] = why
    out["failed_rules"] = why_not
    out = out.sort_values(["score", "specificity_index"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out
