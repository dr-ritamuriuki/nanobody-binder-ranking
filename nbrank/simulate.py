"""Simulate a phage display campaign with alternating positive/negative selection.

The simulation is deliberately explicit: every clone has a latent affinity for the
pre-fusion (on-target) and post-fusion (off-target) conformation, and the selection
model is a simple occupancy term. Nothing here is fitted to real measurements; the
module exists so the ranking pipeline can be exercised end to end, and so that the
ground-truth labels needed to score the ranking are available.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Camelid VHH hallmark positions carry F/E/R/G in framework 2.
FR1 = "QVQLVESGGGLVQAGGSLRLSCAAS"
FR2 = "MGWFRQAPGKEREFVA"
FR3 = "RFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
FR4 = "WGQGTQVTVSS"


@dataclass
class CampaignConfig:
    n_clones: int = 4000
    rounds: int = 4
    depth: int = 150_000
    frac_specific: float = 0.012
    frac_cross: float = 0.035
    frac_sticky: float = 0.020
    seed: int = 7
    depletion: float = 0.80
    pcr_noise: float = 0.35
    transfer_size: int = 20_000
    classes: tuple = field(
        default=("specific", "cross_reactive", "sticky", "background"))


def _random_cdr(rng: np.random.Generator, lo: int, hi: int) -> str:
    n = int(rng.integers(lo, hi + 1))
    return "".join(rng.choice(list(AA), size=n))


def _assemble(cdr1: str, cdr2: str, cdr3: str) -> str:
    return FR1 + cdr1 + FR2 + cdr2 + FR3 + cdr3 + FR4


def build_library(cfg: CampaignConfig):
    """Return (sequences, labels, kd_pre, kd_post, kd_matrix) for a synthetic VHH library."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_clones
    n_spec = round(n * cfg.frac_specific)
    n_cross = round(n * cfg.frac_cross)
    n_sticky = round(n * cfg.frac_sticky)

    labels = np.array(
        ["specific"] * n_spec + ["cross_reactive"] * n_cross
        + ["sticky"] * n_sticky
        + ["background"] * (n - n_spec - n_cross - n_sticky)
    )
    rng.shuffle(labels)

    # log10 Kd in molar. Specific binders are tight on pre-fusion and weak on post-fusion.
    kd_pre = np.empty(n)
    kd_post = np.empty(n)
    # Matrix affinity: binding to plate, blocking agent or capture reagent rather
    # than to the target at all. These are the clones a counter-selection arm and
    # a specificity index have to discard.
    kd_matrix = np.full(n, 0.0)
    for i, lab in enumerate(labels):
        if lab == "specific":
            # A real campaign yields a few very tight binders and a tail of
            # modest ones whose selectivity window is narrow.
            kd_pre[i] = rng.normal(-8.0, 0.7)
            kd_post[i] = rng.normal(-6.2, 0.9)
            if kd_post[i] < kd_pre[i] + 0.4:
                kd_post[i] = kd_pre[i] + abs(rng.normal(0.5, 0.3))
        elif lab == "cross_reactive":
            kd_pre[i] = rng.normal(-7.6, 0.7)
            kd_post[i] = kd_pre[i] + rng.normal(0.15, 0.35)
        elif lab == "sticky":
            kd_pre[i] = rng.normal(-5.0, 0.8)
            kd_post[i] = rng.normal(-5.0, 0.8)
            kd_matrix[i] = rng.normal(-7.4, 0.6)
        else:
            kd_pre[i] = rng.normal(-4.6, 0.9)
            kd_post[i] = rng.normal(-4.6, 0.9)
            kd_matrix[i] = rng.normal(-3.8, 1.0)

    # Real libraries contain clonal families: a parent and its close relatives,
    # differing by one or two residues. Target-driven classes are grouped into
    # families so that cluster size carries information; background clones are
    # singletons.
    seqs: list[str] = [""] * n
    family = np.full(n, -1, dtype=int)
    by_class: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(i)

    fam_id = 0
    for lab, idx in by_class.items():
        rng.shuffle(idx)
        pos = 0
        while pos < len(idx):
            size = 1 if lab in ("background", "sticky") else int(rng.integers(1, 5))
            members = idx[pos:pos + size]
            pos += size
            base_cdr3 = (_random_cdr(rng, 14, 21) if lab != "background"
                         else _random_cdr(rng, 5, 20))
            for m in members:
                cdr3 = list(base_cdr3)
                for _ in range(int(rng.integers(0, 3))):
                    p = int(rng.integers(0, len(cdr3)))
                    cdr3[p] = str(rng.choice(list(AA)))
                seqs[m] = _assemble(_random_cdr(rng, 5, 8), _random_cdr(rng, 6, 9),
                                    "".join(cdr3))
                family[m] = fam_id
                if len(members) > 1:
                    # Relatives share affinity, with the spread of a maturation step.
                    kd_pre[m] += rng.normal(0, 0.25)
                    kd_post[m] += rng.normal(0, 0.25)
            fam_id += 1

    return seqs, labels, kd_pre, kd_post, kd_matrix


def _occupancy(kd_log10: float | np.ndarray, conc_log10: float = -7.0):
    kd = np.power(10.0, kd_log10)
    conc = 10.0 ** conc_log10
    return conc / (conc + kd)


def _transfer(rng: np.random.Generator, w: np.ndarray, size: int) -> np.ndarray:
    """Carry a finite number of phage into the next round."""
    drawn = rng.multinomial(size, w).astype(float)
    total = drawn.sum()
    return drawn / total if total else w


def run_campaign(cfg: CampaignConfig | None = None):
    """Simulate alternating positive (pre-fusion) and negative (post-fusion) rounds.

    Returns a dict with per-round count vectors for the on-target arm and for a
    parallel counter-selection arm panned on the post-fusion conformation only.
    """
    cfg = cfg or CampaignConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    seqs, labels, kd_pre, kd_post, kd_matrix = build_library(cfg)
    n = len(seqs)

    start = rng.dirichlet(np.ones(n) * 0.9)
    counts_pos = [rng.multinomial(cfg.depth, start)]
    counts_neg = [counts_pos[0].copy()]

    w_pos = start.copy()
    w_neg = start.copy()
    keep_pre = _occupancy(kd_pre)
    keep_post = _occupancy(kd_post)
    keep_matrix = _occupancy(kd_matrix)

    for r in range(1, cfg.rounds + 1):
        # On-target arm: capture on pre-fusion, with matrix binders riding along,
        # then a depletion step on the post-fusion conformation.
        captured = np.maximum(keep_pre, keep_matrix)
        gain = captured * (1.0 - cfg.depletion * keep_post)
        w_pos = w_pos * np.maximum(gain, 1e-12)
        w_pos = w_pos / w_pos.sum()

        # Counter-selection arm: capture on post-fusion only, same matrix.
        w_neg = w_neg * np.maximum(np.maximum(keep_post, keep_matrix), 1e-12)
        w_neg = w_neg / w_neg.sum()

        # Only a limited number of phage are carried into the next round, so rare
        # clones are lost at random however good they are.
        w_pos = _transfer(rng, w_pos, cfg.transfer_size)
        w_neg = _transfer(rng, w_neg, cfg.transfer_size)

        # Amplification is uneven: a few clones jackpot during rescue and PCR.
        noisy_pos = rng.lognormal(0.0, cfg.pcr_noise, n) * w_pos
        noisy_neg = rng.lognormal(0.0, cfg.pcr_noise, n) * w_neg
        if noisy_pos.sum() == 0 or noisy_neg.sum() == 0:
            raise RuntimeError("selection collapsed; raise transfer_size")
        counts_pos.append(rng.multinomial(cfg.depth, noisy_pos / noisy_pos.sum()))
        counts_neg.append(rng.multinomial(cfg.depth, noisy_neg / noisy_neg.sum()))

    return {
        "sequences": seqs,
        "labels": labels,
        "kd_pre_log10": kd_pre,
        "kd_post_log10": kd_post,
        "kd_matrix_log10": kd_matrix,
        "counts_pre": np.vstack(counts_pos),
        "counts_post": np.vstack(counts_neg),
        "config": cfg,
    }
