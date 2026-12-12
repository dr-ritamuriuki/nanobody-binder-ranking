import numpy as np
import pandas as pd
import pytest

from nbrank.pipeline import evaluate, run
from nbrank.ranking import MAX_POINTS, RULES, rank_clones, score_row
from nbrank.simulate import CampaignConfig, run_campaign


def _row(**kw):
    base = {"enrichment_pre": 6.0, "enrichment_post": -5.0, "specificity_index": 11.0,
            "monotonic_fraction": 1.0, "cluster_size": 4, "cpm_final": 900.0,
            "cdr3_length": 16, "paratope_proxy": 60.0, "vhh_hallmark": True,
            "n_liabilities": 0, "liabilities": ""}
    base.update(kw)
    return pd.Series(base)


def test_an_ideal_clone_scores_near_the_ceiling():
    score, passed, _ = score_row(_row())
    assert score >= 90
    assert len(passed) == len(RULES)


def test_score_never_leaves_the_zero_to_hundred_range():
    assert score_row(_row(n_liabilities=20))[0] == 0.0
    assert score_row(_row())[0] <= 100.0
    assert MAX_POINTS <= 110


def test_dropout_alone_does_not_count_as_specificity():
    """A clone absent from the counter-selection arm but not enriched on target."""
    dropout = _row(enrichment_pre=-0.5, enrichment_post=-8.0, specificity_index=7.5,
                   monotonic_fraction=0.25, cluster_size=1, cpm_final=120.0)
    real = _row()
    assert score_row(dropout)[0] < score_row(real)[0] - 40


def test_off_target_enrichment_is_penalised():
    sticky = _row(enrichment_post=4.0, specificity_index=0.4)
    assert score_row(sticky)[0] < score_row(_row())[0]
    assert any("post-fusion" in r for r in score_row(sticky)[2])


def test_liabilities_reduce_the_score_and_are_named():
    clean = score_row(_row())[0]
    flagged = score_row(_row(n_liabilities=2, liabilities="free_cysteine;deamidation_NG"))
    assert flagged[0] < clean
    assert any("liabilit" in r for r in flagged[2])


def test_rank_clones_orders_and_numbers_rows():
    table = pd.DataFrame([_row(), _row(enrichment_pre=-2.0, specificity_index=-1.0,
                                       monotonic_fraction=0.0, cluster_size=1,
                                       cpm_final=10.0, paratope_proxy=20.0)])
    out = rank_clones(table)
    assert list(out["rank"]) == [1, 2]
    assert out.loc[0, "score"] > out.loc[1, "score"]
    assert {"passed_rules", "failed_rules"} <= set(out.columns)


@pytest.mark.parametrize("seed", [7, 42])
def test_pipeline_recovers_specific_binders(seed):
    d = run_campaign(CampaignConfig(n_clones=1500, depth=60_000, seed=seed))
    ranked = run(d["counts_pre"], d["counts_post"], d["sequences"])
    labels = pd.Series(d["labels"], index=d["sequences"])
    y = (ranked["sequence"].map(labels) == "specific").astype(int)
    assert len(ranked) > 20
    assert y.sum() > 0
    m = evaluate(ranked, y, k=25)
    assert m["roc_auc"] > 0.7
    assert ranked["score"].is_monotonic_decreasing


def test_pipeline_rejects_an_empty_selection():
    counts = np.zeros((3, 4), dtype=int)
    with pytest.raises(ValueError):
        run(counts, counts, [f"S{i}" for i in range(4)])
