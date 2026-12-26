"""Isolate donor truth, hindsight receipts, label attribution and per-stream depletion."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hashlib
import itertools

from check_triad_route import history, score_one, sources
from triad_route_scores import outcome, reference, route


def test_all_short_binary_worlds():
    for size in range(1, 5):
        for vals in itertools.product(range(8), repeat=size):
            x, y, z = [(np.array(vals) >> j) & 1 for j in range(3)]
            f, free, sent, seen, gain, _ = route(x, y, z)
            expected = history(x, y, z)
            assert all(
                a.tolist() == list(b) for a, b in zip((f, free, sent, seen), expected, strict=True)
            )
            assert gain.cumsum().min() >= -1
            assert np.all((sent == x) | (sent == y))
            assert (sent == z).sum() - (y == z).sum() == gain.sum()


@pytest.mark.parametrize("step", range(8))
def test_output_fixed_before_each_receipt(step):
    k = np.zeros(8, int)
    s = 1 - k
    old = np.array([1, 1, 0, 1, 1, 1, 0, 0])
    new = old.copy()
    new[step:] = 1 - new[step:]
    for a, b in zip(route(s, k, old)[:3], route(s, k, new)[:3], strict=True):
        np.testing.assert_array_equal(a[: step + 1], b[: step + 1])


def test_no_budget_reopen_even_if_wins_would_have_paid():
    b = np.zeros(6, int)
    truth = np.array([1, 1, 0, 1, 1, 1])
    f, free, sent, _, net, gross = route(1 - b, b, truth)
    assert f.tolist() == [0, 0, 3, 1, 1, 1]
    assert free.tolist() == [0, 0, 1, 1, 1, 1] and sent.tolist() == [0, 0, 1, 0, 0, 0]
    assert net.sum() == -1 and gross.sum() == 2


def test_unanswered_agreement_leaves_evidence_unchanged():
    b = np.zeros(5, int)
    s = np.array([1, 0, 1, 0, 1])
    flags = route(s, b, np.ones(5, int))[0]
    assert flags.tolist() == [0, 0, 0, 0, 3]


@pytest.mark.parametrize("seed", range(10))
def test_three_way_conservation(seed):
    rng = np.random.default_rng(seed)
    out, k, r, p, y, t = rng.integers(2, size=(6, 200))
    b = np.where(p, k, r)
    batch = hashlib.sha256()
    one = hashlib.sha256()
    stats, table = outcome(out, b, k, r, y, t.astype(bool), batch)
    assert (stats, table) == score_one(out.tolist(), y, k, r, b, t, one)
    assert one.digest() == batch.digest()
    assert stats[2] == stats[6] + stats[7]
    assert stats[4] == sum(z[1] for z in table)
    assert sum(z[0] for z in table) == (out != b).sum()
    assert all(z[0] >= z[1] + z[4] and z[1] == z[2] + z[3] for z in table)
    assert outcome(r, b, k, r, y, t.astype(bool), one)[1][0] == [0] * 5


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("seed", [167, 311, 547, 649])
def test_donor_and_receiver_prefixes(side, seed):
    rng = np.random.default_rng(seed)
    pair = [(rng.normal(size=(93, 4)), rng.integers(2, size=93)) for _ in range(2)]
    original = reference(pair, side, seed)
    np.testing.assert_array_equal(original, sources(pair, side, seed))
    for i, (x, y) in enumerate(pair):
        y[48 if i == side else 24 :] = 1 - y[48 if i == side else 24 :]
        if i != side:
            x[24:] = rng.normal(size=x[24:].shape)
    np.testing.assert_array_equal(original, reference(pair, side, seed))
    pair[1 - side][1][:24] = 1 - pair[1 - side][1][:24]
    altered = reference(pair, side, seed)
    for j in (1, 2):
        np.testing.assert_array_equal(original[j], altered[j])
    for j in (0, 3):
        np.testing.assert_array_equal(original[j], 1 - np.asarray(altered[j]))
