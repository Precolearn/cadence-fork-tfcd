"""Enumerate unfilled and padded slots, enforce chronological decisions and fixed budgets."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from itertools import combinations, permutations, product

from check_intent_quota import ballot, charge, picks, random_orders
from intent_quota_scores import allocate, count_alive, payments, permuted, schedules


def brute(path, orders):
    good = paid = free = 0
    for order in orders:
        gain = 0
        for i in order:
            if gain >= 0:
                gain += path[i]
            free += path[i]
        paid += gain
        good += gain >= 0
    return [good, paid, free]


@pytest.mark.parametrize("n", [4, 8])
def test_short_windows_with_missing_disagreements(n):
    paths = np.array(
        [row + (0,) * (n - size) for size in range(n + 1) for row in product((-1, 1), repeat=size)],
        dtype="i1",
    )
    for by_block in (True, False):
        actual = count_alive(paths, by_block)
        options = (
            list(product(*(range(j, j + 4) for j in range(0, n, 4))))
            if by_block
            else list(combinations(range(n), n // 4))
        )
        for path, got in zip(paths.tolist(), actual.tolist(), strict=True):
            assert got == ballot(path, by_block) == brute(path, options)
    choices = list(permutations(range(n), n // 4))
    for path in paths.tolist():
        assert permuted(path.count(1), path.count(-1), n) == random_orders(path) == brute(path, choices)


@pytest.mark.parametrize("span", [4, 32])
@pytest.mark.parametrize("used", [0, 1, 3, 4, 7, 8, 11, 29, 31, 32])
def test_quota_and_nonanticipation(span, used):
    wishes = np.array([[False] * used + [True] * (32 - used), [True] * used + [False] * (32 - used)])
    plan = allocate(wishes, span)
    for path, marks in zip(wishes, plan, strict=True):
        assert list(picks(path.astype("u1").tobytes(), span == 4)) == marks.tolist()
        assert (marks > 0).sum() == 8
    for t in range(32):
        altered = wishes.copy()
        altered[:, t + 1 :] = ~altered[:, t + 1 :]
        assert np.array_equal(allocate(altered, span)[:, : t + 1], plan[:, : t + 1])


@pytest.mark.parametrize("seed", range(4))
def test_allocations_and_forced_counts(seed):
    rng = np.random.default_rng(seed)
    x = rng.choice([-1, 1], size=(40, 32)).astype("i1")
    x[0, 4:] = 0
    x[1, :] = 0
    for plan in schedules(x):
        records = payments(x, plan)
        for a, b, c in zip(x.tolist(), plan.tolist(), records.tolist(), strict=True):
            assert c == charge(a, b)
            assert c[3] + c[4] == 8 and c[0] == c[9] + c[10] and c[1] == c[11] + c[12]
        assert records[1, 5:7].sum() == 8 and records[1, 7:9].sum() == 0


def test_late_order_reversal_can_change_only_stopped_value():
    t = [1] * 4 + [-1] * 4
    assert ballot(t, True) == [16, 0, 0]
    assert ballot(t[::-1], True) == [0, -16, 0]
    assert random_orders(t) == random_orders(t[::-1])


def test_limit_and_bad_schedule():
    path = np.ones((1, 32), dtype="i1")
    with pytest.raises(RuntimeError, match="quota"):
        payments(path, path)
    with pytest.raises(RuntimeError, match="shape"):
        allocate(path, 8)
