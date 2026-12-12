"""Command-line entry point: nbrank."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .pipeline import evaluate, run
from .simulate import CampaignConfig, run_campaign


def _load_counts(path: Path):
    """Read a counts matrix: rows are rounds, the first column is the round label."""
    df = pd.read_csv(path)
    seqs = list(df.columns[1:])
    mat = df.iloc[:, 1:].to_numpy()
    return mat, seqs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="nbrank", description=__doc__)
    p.add_argument("--version", action="version", version=f"nbrank {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write a synthetic campaign to disk")
    s.add_argument("-o", "--outdir", type=Path, default=Path("data"))
    s.add_argument("--clones", type=int, default=4000)
    s.add_argument("--depth", type=int, default=300_000)
    s.add_argument("--seed", type=int, default=7)

    r = sub.add_parser("rank", help="rank clones from counts")
    r.add_argument("--pre", type=Path, required=True)
    r.add_argument("--post", type=Path, required=True)
    r.add_argument("-o", "--out", type=Path, default=Path("ranked.csv"))
    r.add_argument("--identity", type=float, default=0.80)
    r.add_argument("--min-count", type=int, default=5)
    r.add_argument("--truth", type=Path, help="optional labels for scoring")
    r.add_argument("--top", type=int, default=50)

    a = p.parse_args(argv)

    if a.cmd == "simulate":
        a.outdir.mkdir(parents=True, exist_ok=True)
        d = run_campaign(CampaignConfig(n_clones=a.clones, depth=a.depth, seed=a.seed))
        seqs = d["sequences"]
        for name, key in (("counts_pre.csv", "counts_pre"), ("counts_post.csv", "counts_post")):
            df = pd.DataFrame(d[key], columns=seqs)
            df.insert(0, "round", [f"R{i}" for i in range(d[key].shape[0])])
            df.to_csv(a.outdir / name, index=False)
        pd.DataFrame({"sequence": seqs, "label": d["labels"]}).to_csv(
            a.outdir / "truth.csv", index=False)
        print(f"wrote {a.outdir}/counts_pre.csv, counts_post.csv, truth.csv")
        return 0

    pre, seqs = _load_counts(a.pre)
    post, seqs2 = _load_counts(a.post)
    if seqs != seqs2:
        print("error: the two count matrices do not share the same clones", file=sys.stderr)
        return 2

    ranked = run(pre, post, seqs, min_final_count=a.min_count, identity=a.identity)
    ranked.to_csv(a.out, index=False)
    print(f"ranked {len(ranked)} clones -> {a.out}")

    if a.truth:
        truth = pd.read_csv(a.truth).set_index("sequence")["label"]
        y = (ranked["sequence"].map(truth) == "specific").astype(int)
        metrics = evaluate(ranked, y, k=a.top)
        print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
