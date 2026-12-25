"""Compare feasible monotone decisions with concrete disjoint conflict certificates."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_vote_strength import certify, conflicts, gap_ceiling, scalar_margin
from vote_strength_eval import local_margin, monotone, threshold


def all_rules():
    grid = list(product(range(2), repeat=2))
    for bits in product([False, True], repeat=4):
        rule = dict(zip(grid, bits, strict=True))
        if all(not rule[i, j] or rule[a, h] for i, j in grid for a, h in grid if a >= i and h <= j):
            yield rule


def test_exhaustive_two_by_two_frontiers_and_conflict_witnesses():
    rules = list(all_rules())
    assert len(rules) == 6
    for kinds in product(range(4), repeat=4):
        records = []
        for (a, h), flags in zip(product(range(2), repeat=2), kinds, strict=True):
            for win in (False, True):
                if flags & (1 << win):
                    records.append((a, h, -1, win))
        best = max(sum(rule[a, h] == win for a, h, _, win in records) for rule in rules)
        cut = max(sum(((a - h) > k) == win for a, h, _, win in records) for k in range(-2, 2))
        assert best == monotone(records) == len(records) - len(conflicts(records))
        assert cut == threshold(records) == gap_ceiling(records)


def test_an_equal_pair_cannot_be_decided_both_ways():
    records = [(10, 4, 0, False), (10, 4, 0, True)]
    assert monotone(records) == 1
    assert conflicts(records) == [(1, 0)]


def test_no_witness_can_be_charged_twice():
    records = [(2, 8, 0, True), (4, 3, 0, False), (8, 1, 0, False)]
    assert monotone(records) == 2
    assert len(conflicts(records)) == 1


def test_crossed_pairs_do_not_force_a_conflict():
    records = [(0, 0, 0, True), (2, 2, 0, False)]
    assert conflicts(records) == []
    assert monotone(records) == 2
    assert threshold(records) == 1


def test_conditioning_must_separate_incompatible_histories():
    choices = [(1, 1, 0, 0, 1, 2, 7, 1), (0, 1, 0, 0, 0, 4, 5, -1)]
    row = certify(choices)
    assert row["monotone"] == 1
    assert row["three"] == row["conditioned"] == row["oracle"] == 2


def test_ties_leave_the_local_choice_in_place():
    choices = [(1, 1, 0, 0, 1, 2, 2, 1), (1, 0, 1, 1, 1, 4, 4, -1)]
    row = certify(choices)
    assert row["strong"] == row["H"] == 1 and row["moved"] == row["won"] == 0
    assert row["ties"] == 2


@pytest.mark.parametrize("seed", [117, 119, 121])
def test_local_score_only_uses_delivered_slots(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(84, 4))
    labels = rng.integers(2, size=len(x))
    scores = local_margin(x, labels)
    assert scores[0] == 0
    assert np.allclose(scores, scalar_margin(x, labels), rtol=0, atol=1e-12)
    alternate = labels.copy()
    alternate[31:] ^= 1
    assert np.array_equal(local_margin(x, alternate)[:32], scores[:32])
    alternate = labels.copy()
    alternate[:31] ^= 1
    assert np.array_equal(local_margin(x, alternate)[55:], scores[55:])


def test_ring_wrap_and_slot_ties():
    x = np.tile([1.0, 0.0, 0.0, 0.0], (27, 1))
    labels = np.zeros(len(x), dtype=int)
    labels[24:27] = 1
    scores = local_margin(x, labels)
    assert np.allclose(scores[24:27], [-3.0, -1.0, 1.0])
    assert np.allclose(scores, scalar_margin(x, labels))
