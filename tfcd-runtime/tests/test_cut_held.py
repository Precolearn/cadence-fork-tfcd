"""Check full coverage with unequal breakpoints, signed margins and nested failures."""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_cut_held import consolidate, continuous
from cut_held_scores import analyze, join


@pytest.mark.parametrize("pattern", range(16))
def test_join_only_adjacent_intervals(pattern):
    edges = [-2.0, 0.0, 0.1, 0.5, 2.0]
    mask = [(pattern >> i) & 1 == 1 for i in range(4)]
    runs = join(edges, mask)
    assert runs == continuous([(edges[j], edges[j + 1]) for j in range(4) if mask[j]])
    assert all(b < c for (_, b), (c, _) in pairwise(runs))
    assert [any(a <= x < b for a, b in runs) for x in edges] == [*mask, False]


@pytest.mark.parametrize("seed", range(8))
def test_piecewise_overlay_against_independent_partition(seed):
    g = np.random.default_rng(seed)
    columns = []
    prepared = []
    keys = [30, 2027085501, 3]
    for k in keys:
        curves = []
        for _ in range(40):
            edges = [0.0, *sorted(g.choice([0.25, 0.5, 0.75], size=int(g.integers(4)), replace=False))]
            curves.append((np.array(edges), g.integers(0, 3, len(edges))))
        columns.append(([20, 20], curves))
        starts = sorted({x for xx, _ in curves for x in xx})
        rows = []
        for a, b in zip(starts, [*starts[1:], 1.0], strict=True):
            values = [int(sum(y[(x <= a).sum() - 1] for x, y in curves[j::2])) - 20 for j in range(2)]
            rows.append((a, b, values))
        prepared.append((k, rows))
    assert analyze("test", 0.0, 1.0, columns, keys) == consolidate(("test", 0.0, 1.0), prepared)


def test_first_worst_score_wins_even_when_seed_larger():
    d = consolidate(
        ("x", 0.0, 2.0),
        [(2027085501, [(0.0, 2.0, [-3, -3])]), (0, [(0.0, 1.0, [9, -3]), (1.0, 2.0, [-3, 8])])],
    )
    assert d["records"] == [
        [0.0, 1.0, -3, 2027085501, "fixed", 3],
        [1.0, 2.0, -3, 2027085501, "fixed", 3],
    ]
    assert d["best"] == d["focus_reject"] == [[0.0, 2.0]]
    assert d["survive"] == []


@pytest.mark.parametrize(
    "rows", [[(0.0, 0.4, [2, 1]), (0.5, 1.0, [1, 1])], [(0.0, 0.6, [2, 1]), (0.5, 1.0, [1, 1])]]
)
def test_reject_gaps_and_overlaps(rows):
    with pytest.raises(ValueError, match="partition"):
        consolidate(("x", 0.0, 1.0), [(0, rows), (1, [(0.0, 0.55, [1, 1]), (0.55, 1.0, [1, 1])])])


def test_no_dropping_the_known_violation():
    with pytest.raises(RuntimeError, match="batches"):
        analyze("x", 0.0, 1.0, [], [])
