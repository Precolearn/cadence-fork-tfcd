"""All binary64 bands, singleton holes, path membership, changes of fault support and exact ties."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import math

import check_switch_range as audit
import switch_range_scores as score
from check_switch_immediate import GATE, tighten

L, R = score.LOW, score.STOP


@pytest.mark.parametrize(
    "point", [L, math.nextafter(L, 1.0), 0.5, 0.7114450898773808, math.nextafter(1.0, 0.0), 1.0]
)
def test_closed_singletons(point):
    bans = []
    if point > L:
        bans.append((L, point))
    if point < 1:
        bans.append((math.nextafter(point, 1), R))
    assert score.closed_gaps(bans) == audit.holes(bans) == [[point, point]]
    assert score.select([[point, point]]) == point


@pytest.mark.parametrize("seed", [0, 1, 9, 27, 810, 333])
def test_all_subsets_of_small_floats(seed):
    nums = [audit.number(audit.rank(0.5) + j) for j in range(12)]
    rng = np.random.default_rng(seed)
    for _ in range(36):
        bad = [(L, nums[0]), (nums[-1], R)]
        for _ in range(7):
            a, b = sorted(rng.choice(nums, 2, replace=False))
            bad.append((a, b))
        found = score.closed_gaps(bad)
        assert audit.holes(bad) == found
        for point in nums:
            available = sum(a <= point <= b for a, b in found)
            assert available == int(not any(a <= point < b for a, b in bad))


def test_tie_lower_and_even_rounding():
    assert score.select([[0.75, 1.0], [0.25, 0.5]]) == 0.375
    a = math.nextafter(0.5, 1.0)
    b = math.nextafter(a, 1.0)
    assert score.select([[0.5, a]]) == 0.5
    assert score.select([[a, b]]) == b
    assert score.select([]) is None


@pytest.mark.parametrize("bad", [(0.2, 0.2), (0.5, 0.3), (0.199, R), (1.0, math.inf), (math.nan, R)])
def test_invalid(bad):
    with pytest.raises(RuntimeError):
        score.closed_gaps([bad])


def test_single_shared_event_changes_both_counts():
    rows = score.exact_totals({L: 6, 0.5: 1, R: -7}, [7, 5])
    assert rows == [[L, 0.5, -1, 1], [0.5, R, 0, 2]]
    for x in (L, 0.3, math.nextafter(0.5, L), 0.5, 1.0):
        assert score.pick(rows, x) == audit.lookup(rows, x)
    with pytest.raises(RuntimeError):
        score.pick(rows, R)
    with pytest.raises(RuntimeError):
        score.pick([*rows, rows[0]], L)


def nested():
    rows = [(0, L, 0.5), (1, L, 0.3), (1, 0.3, 0.5), (0, 0.5, R), (680, 0.5, R)]
    asked = np.zeros((5, 680), bool)
    asked[0, 0] = True
    asked[3, -1] = True
    return rows, asked


def test_normal_paths_change_the_requested_sites():
    rows, q = nested()
    assert list(score.clean_partitions(rows, q)) == [[[0], [1, 2]], [[3], [4]]]


@pytest.mark.parametrize("k", range(5))
def test_dropped_last_band_is_rejected(k):
    rows, q = nested()
    with pytest.raises(RuntimeError, match="missing"):
        list(score.clean_partitions(rows[:k], q[:k]))


@pytest.mark.parametrize(
    "where,replacement",
    [(1, (2, L, 0.3)), (2, (1, 0.29, 0.5)), (1, (1, L, 0.51)), (3, (0, 0.51, R)), (4, (679, 0.5, R))],
)
def test_neither_borrow_other_sites_nor_overlap(where, replacement):
    rows, q = nested()
    rows[where] = replacement
    with pytest.raises(RuntimeError):
        list(score.clean_partitions(rows, q))


@pytest.mark.parametrize("earned", [True, False])
@pytest.mark.parametrize("fast,slow,active", [(1.01, 0.03, True), (1.10, 0.01, False), (1.0, 0.1, False)])
def test_strict_conflict_and_tie(earned, fast, slow, active):
    words = np.zeros(GATE + 30, "<u8")
    words[0], words[1], words[5], words[GATE + 28] = 0x5446434400050002, 8, 1, 7
    values = words.view("<f8")
    values[GATE + 4 : GATE + 6] = fast, slow
    values[GATE + 27] = -0.5 if earned else 0.5
    for v in (0.5, math.nextafter(0.5, L)):
        bounds = [L, R]
        tighten(bounds, v, words.tobytes(), 7, 1, earned, np.zeros(4))
        expected = [0.5, R] if v == 0.5 else [L, 0.5]
        assert bounds == (expected if active else [L, R])
    words[1] = 7
    with pytest.raises(ValueError):
        tighten([L, R], 0.5, words.tobytes(), 7, 1, earned, np.zeros(4))


def test_same_threshold_needed_for_both_environments():
    immediate = {"one": {"same": [[L, 0.4, 1, -1], [0.4, R, -1, 1]]}}
    delayed = [dict(fail=[(L, 0.4, 8)], clean=[[L, R, 0, 0, 0, 0, 680]])]
    out = score.regions(immediate, delayed)
    assert not out["joint48"] and out["chosen"] is None
    assert out["joint96"] == [[0.4, 1.0]]
