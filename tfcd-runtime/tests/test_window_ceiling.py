"""Exact small adversarial checks for the stop rule on weighted suffixes."""

import sys
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_window_ceiling import exact, expand, independent, lookup
from window_ceiling import edges, legal, reachable

from tfcd.artifacts import DATA


def test_edges_include_fifo_and_exclude_whole_bank_erasure():
    for n in range(25):
        assert edges(n) == list(expand(n))
    assert edges(0) == [1] and edges(8) == [9] and edges(9) == [10, 5]
    assert edges(24) == [24, 12, 6]
    assert reachable([True] * 40, 4) == {0}
    assert reachable([True] * 40, 5) == {1}
    assert reachable([True] * 40, 14) == {10, 5}


def test_distance_not_squared_and_ambiguous_interval_fails_closed():
    assert exact([(0, -3, 0), (0, -2, 1), (1, -1, 1)]) == 0
    assert exact([(100, -1, 1)] * 2 + [(196, -2, 0)] * 3) == 0
    assert exact([(100, -1, 1)] * 2 + [(256, -2, 0)] * 3) == 1
    with pytest.raises(ValueError, match="unresolved"):
        exact([(1, -2, 0), (1, -1, 1)])


def test_nearest_ties_use_latest_five():
    x = [[1, 0]] * 7
    y = [1, 0, 0, 1, 1, 0, 0]
    assert 6 in lookup(x, y, 6, list(range(6)))


def test_fractional_suffixes_are_not_switchable_without_a_receipt():
    # A 9-slot bank can become 10 or 5 only *after* an arrival.
    rewards = [1 << 4] * 42
    assert legal(rewards, [False] * 42, {9}) == [0] * 23
    assert legal(rewards, [True] + [False] * 41, {9}) == [19] + [20] * 22


def test_exhaustive_three_update_histories():
    hits = [sum(1 << (n - 1) for n in range(1, 25) if (t + n) % 4 in (0, 1)) for t in range(42)]
    for clocks in product((False, True), repeat=3):
        due = [t in (4, 11, 23) and clocks[(4, 11, 23).index(t)] for t in range(42)]
        paths = [(23, [])]
        for t in range(42):
            paths = [
                (m, [*record, (hits[t] >> (n - 1)) & 1])
                for n, record in paths
                for m in (edges(n) if due[t] else [n])
            ]
        assert legal(hits, due, {23}) == [max(sum(p[t : t + 20]) for _, p in paths) for t in range(23)]


def test_corruption_stops_before_admitting_a_window():
    # One corrupted top-rank bit is rejected without needing the remaining 79 rows.
    doc = {"rows": [dict(i=0, cut=160, eligible=[-1]) for _ in range(80)]}
    with pytest.raises(ValueError, match="vote 0 160"):
        independent(deepcopy(doc), (DATA / "inputs.bin").read_bytes())
