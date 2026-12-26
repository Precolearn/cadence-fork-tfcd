"""Exhaust small exact timing controls and distinguish clipping from stopped spending."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fractions import Fraction
from itertools import product

from check_intent_timing import intention, ledger, passage
from intent_timing_scores import chance, intents, move, record


@pytest.mark.parametrize("n", range(11))
def test_first_passage_and_surviving_bridges_by_exhaustion(n):
    totals = {}
    for path in product((-1, 1), repeat=n):
        w = path.count(1)
        free = paid = 0
        for m in range(n + 1):
            if m:
                free += path[m - 1]
                if paid >= 0:
                    paid += path[m - 1]
            v = totals.setdefault((w, m), [0, 0, 0, 0])
            v[0] += int(paid >= 0)
            v[1] += paid
            v[2] += free
            v[3] += 1
    for (w, m), v in totals.items():
        want = tuple(Fraction(x, v[-1]) for x in v[:-1])
        assert chance(w, n, m) == passage(w, n, m) == want


@pytest.mark.parametrize("threshold", [1, 2])
def test_all_ternary_paths_include_agreements(threshold):
    rows = np.array(list(product((-1, 0, 1), repeat=7)), dtype="i1")
    plans = intents(rows, threshold)
    details = record(rows, plans)
    for path, mask, summary in zip(rows.tolist(), plans.tolist(), details.tolist(), strict=True):
        assert bytes(mask) == intention(path, threshold)
        assert summary == ledger([(t, x) for t, x in enumerate(path) if x], mask)


@pytest.mark.parametrize("j", [0, 2, 6, 10, 19])
def test_no_access_to_current_observation(j):
    gains = np.array([[1, 1, -1, -1, 0] * 4], dtype="i1")
    mask = intents(gains, 2)
    gains[:, j:] = 1
    assert np.array_equal(mask[:, : j + 1], intents(gains, 2)[:, : j + 1])


@pytest.mark.parametrize("loss", [0, 9, 10, 11])
def test_early_uses_disagreement_rank_not_attempt_number(loss):
    x = np.ones((1, 21), dtype="i1")
    x[0, loss] = -1
    plan = np.arange(21)[None, :] >= loss
    assert record(x, plan)[0].tolist() == [19 - loss, -1, 21 - loss, 1, 1, int(loss < 10), 20 - loss]


def test_stopping_can_avoid_a_loss_even_with_negative_net():
    x = np.full((1, 4), -1, dtype="i1")
    assert record(x, x != 0)[0].tolist() == [-4, -1, 4, 1, 1, 1, -3]


def test_donor_indices_and_boundary():
    ids = np.arange(3 * 20 * 2 * 620).reshape(3, 20, 2, 620)
    own, orders, models, times, other = move(ids)
    assert np.array_equal(own, ids)
    assert np.array_equal(orders[-1], ids[0])
    assert np.array_equal(models[:, -1], ids[:, 0])
    assert np.array_equal(times[:, :, :, 619], ids[:, :, :, 309])
    assert np.array_equal(other[:, :, 1], ids[:, :, 0])


@pytest.mark.parametrize("args", [(-1, 0, 0), (1, 0, 0), (0, 2, 3), (0, 2, -1)])
def test_impossible_combinatorics_rejected(args):
    with pytest.raises(RuntimeError):
        chance(*args)
