#!/usr/bin/env python3
"""Reproduce every figure and the benchmark table in the README.

    python scripts/make_figures.py

Writes figures/*.png and results.json. Deterministic: the seeds are fixed below.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nbrank.pipeline import evaluate, run
from nbrank.ranking import LIABILITY_PENALTY, PENALTIES, RULES
from nbrank.simulate import CampaignConfig, run_campaign

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
SEEDS = (7, 11, 23, 42, 99)

# Categorical palette, checked for colour-vision separation before use.
CLS = {
    "specific":       ("#0a8f80", "state-specific"),
    "cross_reactive": ("#3a63d0", "cross-reactive"),
    "sticky":         ("#e0562f", "matrix binder"),
    "background":     ("#8b4bb5", "background"),
}
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def campaign(seed: int):
    d = run_campaign(CampaignConfig(seed=seed))
    ranked = run(d["counts_pre"], d["counts_post"], d["sequences"])
    labels = pd.Series(d["labels"], index=d["sequences"])
    ranked["cls"] = ranked["sequence"].map(labels)
    return d, ranked


def fig_dynamics(d, path):
    """Share of the sequenced library held by each class, round by round."""
    counts = np.asarray(d["counts_pre"], dtype=float)
    labels = np.asarray(d["labels"])
    rounds = np.arange(counts.shape[0])
    totals = counts.sum(axis=1)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for cls, (col, name) in CLS.items():
        m = labels == cls
        share = counts[:, m].sum(axis=1) / totals * 100.0
        ax.plot(rounds, share, color=col, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.annotate(name, (rounds[-1], share[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=9,
                    color=INK, fontweight="normal")
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"R{r}" for r in rounds])
    ax.set_xlabel("selection round (on-target arm)")
    ax.set_ylabel("share of sequenced library (%)")
    ax.set_xlim(-0.2, rounds[-1] + 1.45)
    ax.set_ylim(-2, 100)
    ax.set_title("Four rounds take the library from background to binders",
                 loc="left", fontsize=10.5, fontweight="bold", pad=10)
    fig.savefig(path)
    plt.close(fig)


def fig_specificity(ranked, path):
    """The plane the ranking actually works in."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.axhspan(-14, 0.5, color="#0a8f80", alpha=0.04, zorder=0)
    ax.axvline(3.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.axhline(2.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    for cls, (col, name) in CLS.items():
        s = ranked[ranked["cls"] == cls]
        ax.scatter(s["enrichment_pre"], s["enrichment_post"], s=34, c=col,
                   label=name, alpha=0.85, linewidths=0.8, edgecolors="white", zorder=3)
    ax.annotate("enriched on target →", xy=(0.97, 0.06), xycoords="axes fraction",
                ha="right", fontsize=8.5, color=MUTED)
    ax.annotate("↑ also enriched off target (penalised)", xy=(0.03, 0.94),
                xycoords="axes fraction", ha="left", fontsize=8.5, color=MUTED)
    ax.set_xlabel("log2 enrichment, pre-fusion arm")
    ax.set_ylabel("log2 enrichment, post-fusion arm")
    ax.set_title("Counter-selection separates state-specific binders from sticky ones",
                 loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=8.5, ncols=2, handletextpad=0.3,
              columnspacing=1.1)
    fig.savefig(path)
    plt.close(fig)


def fig_scores(ranked, path):
    """Where each class lands on the 0-100 scale."""
    rng = np.random.default_rng(3)
    order = ["specific", "cross_reactive", "sticky", "background"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, cls in enumerate(order):
        col = CLS[cls][0]
        s = ranked.loc[ranked["cls"] == cls, "score"].to_numpy()
        y = i + rng.uniform(-0.17, 0.17, len(s))
        ax.scatter(s, y, s=22, c=col, alpha=0.55, linewidths=0, zorder=2)
        med = float(np.median(s)) if len(s) else 0.0
        ax.plot([med, med], [i - 0.3, i + 0.3], color=col, linewidth=2.5, zorder=3)
        ax.annotate(f"median {med:.0f}", (med, i + 0.34), fontsize=8.5,
                    color=INK, ha="center")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLS[c][1] for c in order])
    ax.set_xlabel("rule-based score (0–100)")
    ax.set_ylim(-0.6, len(order) - 0.25)
    ax.grid(axis="y", visible=False)
    ax.set_title("Score separation by true class", loc="left",
                 fontsize=10.5, fontweight="bold", pad=10)
    fig.savefig(path)
    plt.close(fig)


def fig_roc(ranked, path):
    """The rule set against the two single-number baselines."""
    y = (ranked["cls"] == "specific").astype(int).to_numpy()
    series = [
        ("rule-based score", ranked["score"].to_numpy(), "#0a8f80", 2.4),
        ("on-target enrichment only", ranked["enrichment_pre"].to_numpy(), "#3a63d0", 1.8),
        ("specificity index only", ranked["specificity_index"].to_numpy(), "#8b4bb5", 1.8),
    ]
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, zorder=1)
    out = {}
    for name, score, col, lw in series:
        fpr, tpr, _ = roc_curve(y, score)
        auc = roc_auc_score(y, score)
        out[name] = round(float(auc), 3)
        ax.plot(fpr, tpr, color=col, linewidth=lw, zorder=3,
                label=f"{name}  (AUC {auc:.2f})")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Combining the rules beats either number alone", loc="left",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)
    return out


def fig_explain(ranked, path):
    """Why the top-ranked clone scored what it did."""
    row = ranked.iloc[0]
    names, pts, cols = [], [], []
    for rule in RULES:
        ok = bool(rule.test(row))
        names.append(rule.reason)
        pts.append(rule.points if ok else 0)
        cols.append("#0a8f80" if ok else GRID)
    for rule in PENALTIES:
        if bool(rule.test(row)):
            names.append(rule.reason)
            pts.append(-rule.points)
            cols.append("#e0562f")
    nl = int(row.get("n_liabilities", 0) or 0)
    if nl:
        names.append(f"{nl} developability liability flag(s)")
        pts.append(-LIABILITY_PENALTY * nl)
        cols.append("#e0562f")

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, pts, color=cols, height=0.62, zorder=3)
    for y, p in zip(ypos, pts):
        if p:
            ax.annotate(f"{p:+d}", (p, y), xytext=(5 if p > 0 else -5, 0),
                        textcoords="offset points", va="center",
                        ha="left" if p > 0 else "right", fontsize=8.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("points contributed")
    ax.set_title(f"Score breakdown for {row['clone_id']} (total {row['score']:.0f}/100)",
                 loc="left", fontsize=10.5, fontweight="bold", pad=10)
    fig.savefig(path)
    plt.close(fig)
    return row


def main() -> int:
    d, ranked = campaign(SEEDS[0])
    fig_dynamics(d, OUT / "fig1_selection_dynamics.png")
    fig_specificity(ranked, OUT / "fig2_specificity_map.png")
    fig_scores(ranked, OUT / "fig3_score_separation.png")
    baselines = fig_roc(ranked, OUT / "fig4_benchmark_roc.png")
    top = fig_explain(ranked, OUT / "fig5_score_breakdown.png")

    # Repeat over seeds so the headline numbers carry a spread, not one lucky run.
    runs = []
    for seed in SEEDS:
        _, rk = campaign(seed)
        y = (rk["cls"] == "specific").astype(int)
        m = evaluate(rk, y, k=50)
        m["seed"] = seed
        m["auc_enrichment_only"] = round(
            float(roc_auc_score(y, rk["enrichment_pre"])), 3)
        m["auc_specificity_only"] = round(
            float(roc_auc_score(y, rk["specificity_index"])), 3)
        runs.append(m)

    df = pd.DataFrame(runs)
    summary = {
        "seeds": list(SEEDS),
        "campaigns": len(SEEDS),
        "mean_candidates": int(df["n_candidates"].mean()),
        "mean_true_specific": int(df["n_true_specific"].mean()),
        "roc_auc_mean": round(float(df["roc_auc"].mean()), 3),
        "roc_auc_sd": round(float(df["roc_auc"].std(ddof=0)), 3),
        "average_precision_mean": round(float(df["average_precision"].mean()), 3),
        "precision_at_50_mean": round(float(df["precision_at_50"].mean()), 3),
        "recall_at_50_mean": round(float(df["recall_at_50"].mean()), 3),
        "baseline_auc_enrichment_only": round(float(df["auc_enrichment_only"].mean()), 3),
        "baseline_auc_specificity_only": round(float(df["auc_specificity_only"].mean()), 3),
        "single_run_auc": baselines,
        "top_clone": {
            "clone_id": str(top["clone_id"]),
            "score": float(top["score"]),
            "enrichment_pre": round(float(top["enrichment_pre"]), 2),
            "specificity_index": round(float(top["specificity_index"]), 2),
            "cluster_size": int(top["cluster_size"]),
        },
        "per_seed": runs,
    }
    (OUT.parent / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
