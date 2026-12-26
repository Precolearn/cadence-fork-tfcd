"""Adversarial orientation, calendars, separate budgets and exhaustive prediction sets."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_old_direction as check
import old_direction_scores as s


def strings(hist, limit):
    return {
        (
            tuple(old[i] for i, count in enumerate(hist) for _ in range(count[0])),
            tuple(old[i] ^ active[i] for i, count in enumerate(hist) for _ in range(count[1])),
        )
        for old in product((0, 1), repeat=len(hist))
        for active in product((0, 1), repeat=len(hist))
        if (all(active) if limit is None else sum(active) <= limit)
    }


def distances(a, b):
    return {
        tuple(
            sum(i != j for i, j in zip(left, right, strict=True))
            for left, right in zip(x, y, strict=True)
        )
        for x in a
        for y in b
    }


def low(costs, step):
    return [min((y for x, y in costs if x <= step * t), default=-1) for t in range(13)]


@pytest.mark.parametrize(
    "hist",
    [
        [(0, 0)],
        [(2, 0), (0, 2)],
        [(1, 0), (2, 2)],
        [(1, 1), (1, 1)],
        [(2, 1), (1, 2)],
        [(1, 1), (1, 1), (1, 1)],
        [(0, 1), (1, 0), (2, 1)],
    ],
)
def test_exhaustive_short_strings(hist):
    n = len(hist)
    a = strings(hist, None)
    for m in range(n):
        b = strings(hist, m)
        between = distances(a, b)
        observations = []
        for old in product(*(list(product((0, 1), repeat=x)) for x, y in hist)):
            for new in product(*(list(product((0, 1), repeat=y)) for x, y in hist)):
                items = list(zip(old, new, strict=True))
                counts = [(len(u), len(v), sum(u), sum(v)) for u, v in items]
                labels = {(sum(old, ()), sum(new, ()))}
                first = distances(a, labels)
                second = distances(b, labels)
                got = s.audit(counts, m)
                assert got == check.pair_costs(items, m)
                assert got == [min(map(sum, p)) for p in (first, second, between)] + [
                    low(first, 1),
                    low(second, 1),
                    low(between, 2),
                ]
                observations.append((first, second))
        for i, j in product(range(3), repeat=2):
            actual = any(
                all(any(x <= i and y <= j for x, y in costs) for costs in obs) for obs in observations
            )
            assert actual == any(x <= 2 * i and y <= 2 * j for x, y in between)


def test_separate_limits_are_stronger():
    _, _, d, _, _, front = s.audit([(3, 3, 0, 3)], 0)
    assert d <= 4 and front[1] == 3


def test_missing_either_side_prevents_distinguishing():
    for empty in [(0, 8, 0, 8), (9, 0, 0, 0)]:
        a, b, d, *_ = s.audit([empty, (3, 3, 0, 3)], 1)
        assert a == b == d == 0


def test_balanced_ceiling_for_short_calendars():
    for n in range(1, 5):
        for budget in range(7):
            for m in range(n):
                best = max(
                    sum(sorted(v)[: n - m])
                    for v in product(range(budget + 1), repeat=n)
                    if sum(v) == budget
                )
                assert best == s.ceiling(n, m, budget, 7)
    assert [s.ceiling(n, n // 2) for n in (21, 9)] == [16, 20]


def test_new_window_starts_at_cut_and_stops_at_42():
    ids = [1] * 680
    truth = np.zeros(680, int)
    guess = np.zeros(656, int)
    truth[123] = truth[202] = 1
    assert s.measure(ids, truth, guess, [1], 160, 0) == [(36, 42, 0, 42)]
    truth[124] = truth[201] = 1
    assert s.measure(ids, truth, guess, [1], 160, 0) == [(36, 42, 1, 41)]
    assert s.measure(ids, truth, guess, [1], 160, 1) == [(36, 42, 35, 1)]
