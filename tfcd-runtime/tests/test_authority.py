"""The evidence limit is retrospective. Later outcomes never enter the comparison."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from authority_eval import CONDITIONS, compare, table, winner
from check_authority import possibilities


@pytest.fixture(scope="module")
def lookup():
    return table()


def test_one_bad_report_costs_two_votes_and_unknowns_count_once(lookup):
    assert possibilities(4, 0, 2, 1) == set(range(3, 7))
    assert lookup[4, 0, 2, 1] == 0
    assert lookup[5, 0, 2, 1] == 1
    assert lookup[0, 5, 2, 1] == -1
    assert lookup[0, 0, 0, 0] == 0


@pytest.mark.parametrize("spec", CONDITIONS)
def test_report_at_the_boundary_changes_only_the_following_choice(spec, lookup):
    lag, b, period = spec
    bits = np.array(list(product((0, 1), repeat=8)), dtype=np.int8)
    z = np.pad(bits, ((0, 0), (0, 5)))
    first = np.ones_like(z)
    second = 1 - first
    picked, metrics = compare(first, second, z, z, 16, spec, lookup)
    assert metrics["false_past"] == 0
    assert np.all(picked[:, : lag + 1] == 0)
    for t in range(8):
        other = z.copy()
        other[:, t:] ^= 1
        end = t + lag + 1
        observed = winner(first, second, other, 16, spec)
        assert np.array_equal(picked[:, :end], observed[:, :end])
    if period == 4:
        shifted = z.copy()
        shifted[:, np.arange(z.shape[1]) % 4 != 0] ^= 1
        assert np.array_equal(winner(first, second, shifted, 16, spec), picked)
    if lag == 0:
        assert np.all(picked[-1, 2 * b + 1 : 9] == 1)


def test_agreements_consume_time_and_bad_labels_cannot_create_a_lead(lookup):
    z = np.ones((1, 11), np.int8)
    c = z.copy()
    h = c.copy()
    h[0, 0] = 0
    history, scores = compare(c, h, z, 1 - z, 16, (0, 0, 1), lookup)
    assert history[0].tolist() == [0] + [1] * 8 + [0] * 2
    assert scores["disputes"] == 1 and scores["compared"] == 0
    assert scores["false_past"] == scores["over"] == 8


def test_trusted_past_does_not_certify_the_next_outcome(lookup):
    z = np.ones((1, 9), np.int8)
    c = z.copy()
    h = 1 - c
    z[0, -1] = 0
    verdict, stats = compare(c, h, z, z, 16, (0, 1, 1), lookup)
    assert verdict[0, -1] == 1
    assert stats["false_past"] == stats["over"] == 0
    assert stats["next_correct"] == stats["compared"] - 1
    verdict2, scores = compare(c, h, z, 1 - z, 16, (0, 1, 1), lookup)
    assert np.array_equal(verdict, verdict2)
    assert scores["false_past"] > 0
