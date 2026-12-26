"""Exhaust subset membership and observations rather than sampling oracle windows."""

import sys
from itertools import combinations, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_scope_window as c
import scope_window_scores as s


def distance(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


@pytest.mark.parametrize("n", range(1, 5))
@pytest.mark.parametrize(("size", "m"), [(2, 0), (2, 1), (3, 1), (3, 2)])
def test_short_families(n, size, m):
    for ids in product(range(size), repeat=n):
        all_switched = (1,) * n
        paths = {
            tuple(int(v in picked) for v in ids)
            for j in range(m + 1)
            for picked in combinations(range(size), j)
        }
        d = min(distance(t, all_switched) for t in paths)
        all_costs = []
        for obs in product((0, 1), repeat=n):
            partial = min(distance(obs, t) for t in paths)
            difficult = min(max(distance(obs, u), distance(obs, all_switched)) for u in paths)
            all_costs.append(difficult)
            a, b, times, w = s.compare(ids, obs, size, m, range(n + 1))
            assert (a, b) == (d, partial)
            for j, t in enumerate(times):
                assert t == next(
                    (
                        step
                        for step in range(1, n + 1)
                        if min(distance(all_switched[:step], p[:step]) for p in paths) > 2 * j
                    ),
                    0,
                )
            sample = tuple(map(int, w))
            assert distance(sample, all_switched) == (d + 1) // 2
            assert min(distance(sample, t) for t in paths) == d // 2
        for b in range(n + 1):
            assert (min(all_costs) <= b) == (d <= 2 * b)


def test_repeat_voices_and_unseen_people():
    ids = [0, 1, 2, 3] * 2
    v = s.compare(ids, [1] * 8, 9, 4)
    assert v == [0, 0, [0] * len(s.BUDGETS), "11111111"]
    p = [i % 8 for i in range(42)]
    assert s.compare(p, [1] * 42, 9, 8)[0] == 0
    p[-1] = 8
    assert s.compare(p, [1] * 42, 9, 8)[2][:2] == [42, 0]


@pytest.mark.parametrize("size", (9, 21))
@pytest.mark.parametrize("b", (0, 1, 2, 4))
def test_midpoint_and_dynamic_program(size, b):
    x = [i % size for i in range(42)]
    e = [int(i % 3 != 0) for i in range(42)]
    z = s.window(x, e, size)
    assert c.verify_row(x, e, size, z) == [14, z[2][1], z[3][1]]
    assert all((v[0] > 2 * b) == bool(v[2][s.BUDGETS.index(b)]) for v in z[2:])
    z[2][3] = "1" * 42
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        c.verify_row(x, e, size, z)


def test_counterweights_are_optional():
    assert c.costs([6, 7, 3], [1, 4, 0]) == [5, 4, 4, 4]
    assert c.costs([2, 0, 1], [2, 0, 1]) == [3, 1, 0, 0]
