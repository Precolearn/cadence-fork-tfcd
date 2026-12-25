"""The same answers can come from a reversal or a change of posture."""

import sys
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_pair_support as audit
import pair_support_scores as study


def words(length):
    return np.asarray(list(product((0, 1), repeat=length)), dtype=np.uint8)


@pytest.mark.parametrize("n", range(1, 10))
def test_every_prefix_against_transitions(n):
    values = words(n)
    fast = study.one_change(values)
    assert np.array_equal(fast, audit.claims(values))
    for k in range(1, n + 1):
        allowed = np.asarray([w for w in words(k) if np.count_nonzero(w[1:] != w[:-1]) <= 1])
        nearest = (values[:, None, :k] != allowed).sum(2).min(1)
        assert np.array_equal(fast[:, k - 1], nearest)


@pytest.mark.parametrize("length", range(1, 8))
def test_two_possible_errors_give_a_common_word(length):
    seq = words(length)
    d = (seq[:, None] != seq).sum(2)
    same = (d <= 1) @ (d <= 1).T
    assert np.array_equal(same, d <= 2)


@pytest.mark.parametrize("m", range(43))
def test_integer_tails(m):
    k = study.threshold(m)
    for d in range(m + 1):
        expected = 3200 * sum(comb(m, j) for j in range(d, m + 1)) <= 2**m
        assert (d >= k) == expected == bool(audit.accept(m)[d])
    assert (k + 1 <= m) == (m >= 16)
    assert (k + 2 <= m) == (m >= 20)


@pytest.mark.parametrize("b", [28, 42])
def test_greedy_lexical_ties_do_not_repeat_or_see_the_future(b):
    x = np.random.default_rng(924).integers(0, 2, size=(120, 4))
    distances = ((x[:, None] - x) ** 2).sum(2).astype(float)
    for n in range(b + 1, 120):
        p = study.matching(distances, n, b)
        expected = audit.pick(distances[:n, :n], b)
        assert p.shape == (2, min(n - b, b))
        assert len(set(p.flatten())) == p.size
        assert np.array_equal(p, expected)
        assert (p[0] < n - b).all() and (p[1] >= n - b).all() and (p[1] < n).all()


def test_distance_cut_uses_only_first_40_observations():
    a = np.arange(120, dtype=float)
    d = (a[:, None] - a) ** 2
    p = study.radius(d)
    assert p == np.quantile(d[np.triu_indices(40, 1)], 0.125)
    d[40:, :] = 10000
    d[:, 40:] = 10000
    assert study.radius(d) == p


@pytest.mark.parametrize("seed", [9, 41, 4193])
def test_masked_future_and_every_corruption(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(-2, 3, (120, 4)).astype(float)
    y = rng.integers(2, size=(2, 120), dtype=np.uint8)
    y[0, :59] = 0
    y[0, 59:] = 1
    y[1] = 0
    t, m = study.clocks(q, y)
    other, covers = audit.rebuild(q, y)
    assert np.array_equal(t, other)
    assert np.array_equal(m, covers)
    for end in (44, 71, 93):
        small = study.clocks(q[:end], y[:, :end])[0]
        idx = [*range(end), 120]
        assert np.array_equal(np.minimum(end, t[:, :, idx]), small)


def test_one_posture_can_move_without_invalidating_the_rule():
    x = np.zeros((120, 4))
    y = (np.arange(120) >= 59).astype("u1")
    x[:, 0] = y
    t, m = study.clocks(x, y[None, :])
    assert t[0].min() == t[3].min() == 120
    assert t[1].max() <= 101
    # At n=87 the 28-split has no matches. The 42-split can reuse 14 early zeroes.
    d = ((x[:, None] - x) ** 2).sum(2)
    for b, expected in ((28, 0), (42, 14)):
        left, right = study.matching(d, 87, b)
        assert int((d[left, right] == 0).sum()) == expected
    assert m[87] == 14
    # Same x, apparent answers change inside one posture.
    a, _ = study.clocks(np.zeros_like(x), y[None, :])
    assert a[0].min() > 59 and a[0].max() <= 101
    assert a[3].min() == 120


def test_early_alarm_cannot_be_replaced_with_a_later_one():
    # Clean happens in time but an earlier single-error scenario already rang.
    row = [60, 1, 14, 3, 0] + [120, 120, 120, 80, 60, 81] * 5
    scores = study.report([row], False)["scores"]
    for v in scores.values():
        assert v["timely"] == v["premature"] == 1
        assert not v["always_timely"] and not any(v["delays"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, 130])
def test_out_of_range_inputs_are_never_treated_as_unsupported(bad):
    x = np.zeros((120, 4))
    x[7, 1] = bad
    with pytest.raises((RuntimeError, ValueError)):
        study.clocks(x, np.ones((1, 120)))
