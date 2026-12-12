import numpy as np

from nbrank.cluster import cluster_cdr3, cluster_sizes
from nbrank.enrichment import cpm, enrichment_table, specificity_index


def test_cpm_rows_sum_to_a_million():
    counts = np.array([[1, 1, 2], [0, 5, 5]])
    out = cpm(counts)
    assert np.allclose(out.sum(axis=1), 1e6)


def test_cpm_handles_an_empty_round():
    out = cpm(np.array([[0, 0], [1, 1]]))
    assert np.isfinite(out).all()


def test_enrichment_is_positive_for_a_clone_that_grows():
    pre = np.array([[100, 100], [10, 400]])
    post = np.array([[100, 100], [100, 100]])
    df = enrichment_table(pre, post, ["A", "B"])
    assert df.loc[1, "enrichment_pre"] > 0
    assert df.loc[0, "enrichment_pre"] < 0


def test_specificity_index_is_a_difference():
    assert specificity_index(np.array([5.0]), np.array([2.0]))[0] == 5.0 - 2.0


def test_identical_sequences_land_in_one_cluster():
    seqs = ["AAAAVVVVLLLL"] * 4
    assign, reps = cluster_cdr3(seqs)
    assert len(reps) == 1
    assert (cluster_sizes(assign) == 4).all()


def test_unrelated_sequences_stay_apart():
    _, reps = cluster_cdr3(["AAAAVVVVLLLL", "WWWWYYYYFFFF"])
    assert len(reps) == 2


def test_point_mutant_joins_its_parent():
    parent = "AAVLYRTWAAVLYR"
    child = "AAVLYRTWAAVLYK"
    _, reps = cluster_cdr3([parent, child], identity=0.8)
    assert len(reps) == 1


def test_abundant_sequence_becomes_the_representative():
    seqs = ["AAVLYRTWAAVLYR", "AAVLYRTWAAVLYK"]
    _, reps = cluster_cdr3(seqs, abundances=np.array([1.0, 99.0]))
    assert reps == [1]
