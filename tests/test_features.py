import pytest

from nbrank.features import (
    count_liabilities,
    extract_cdr3,
    gravy,
    net_charge,
    paratope_proxy,
    sequence_features,
)
from nbrank.simulate import FR1, FR2, FR3, FR4


def _vhh(cdr3: str) -> str:
    return FR1 + "GRTFSSYA" + FR2 + "ISWSGGST" + FR3 + cdr3 + FR4


def test_extract_cdr3_roundtrip():
    assert extract_cdr3(_vhh("AADRSTYWGQ")) == "AADRSTYWGQ"


def test_extract_cdr3_returns_empty_without_anchors():
    assert extract_cdr3("NOTANANTIBODY") == ""


def test_gravy_signs():
    assert gravy("IIIII") > 0        # aliphatic, hydrophobic
    assert gravy("DDDDD") < 0        # acidic, hydrophilic
    assert gravy("") == 0.0


def test_net_charge():
    assert net_charge("KKK") == pytest.approx(3.0)
    assert net_charge("DDD") == pytest.approx(-3.0)
    assert net_charge("KKKDDD") == pytest.approx(0.0)


@pytest.mark.parametrize("cdr3,motif", [
    ("AANGAA", "deamidation_NG"),
    ("AADGAA", "isomerisation_DG"),
    ("AANKSAA", "n_glycosylation"),
    ("AACAA", "free_cysteine"),
])
def test_liability_motifs_detected(cdr3, motif):
    _, hits = count_liabilities(cdr3)
    assert any(h.startswith(motif) for h in hits)


def test_clean_cdr3_has_no_liabilities():
    n, hits = count_liabilities("AAVLYRTWAAVL")
    assert n == 0 and hits == []


def test_paratope_proxy_rewards_longer_aromatic_loops():
    short = paratope_proxy("AAVL")
    long_arom = paratope_proxy("WYFWYFAAVLRTWYFA")
    assert long_arom > short
    assert paratope_proxy("") == 0.0


def test_sequence_features_frame_shape():
    df = sequence_features([_vhh("AADRSTYW"), _vhh("AANGAADRS")])
    assert len(df) == 2
    assert df["vhh_hallmark"].all()
    assert df.loc[1, "n_liabilities"] >= 1
