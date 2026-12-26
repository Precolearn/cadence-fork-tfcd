"""Stress short adaptive schedules, time cutoffs, scoring and tamper detection."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_double_receipt as audit
import check_double_sites as short
import double_receipt_scores as score
from double_receipt_records import ID


def test_direct_mask_enumeration():
    assert short.exhaustive(7, 2) == dict(
        specs=1044, N=1044, unreachable=98937, S=4146, W=2073, same=2556, across=1908
    )


def test_counterexamples():
    def play(*faults):
        return short.branch(16, 6, 0, (0, 5), faults)

    assert 10 not in play()[1] and 10 in play(0)[1]
    assert 6 in play()[1] and 6 not in play(0)[1]
    assert play(0, 20)[2] == (*play(0)[2], 15)
    assert short.branch(12, 12, 1, (0,), (0, 1))[2] == tuple(range(5, 10))
    for length in (12, 40):

        def lost(faults, length=length):
            return sum(t >= 2 for t in short.branch(length, 2, 0, (0, 1), faults)[2])

        assert [lost(bits) for bits in ((), (0,), (12,), (0, 1), (12, 13), (0, 12))] == [5, 5, 5, 5, 5, 6]


@pytest.mark.parametrize("phase,marker", list(product(range(4), (0, 61, 64, 160, 672, 675, 676, 679))))
def test_signed_votes_and_inflight_at_the_horizon(phase, marker):
    mask = audit.base_mask(phase, 0, True)
    j = np.flatnonzero(mask & (np.arange(680) <= marker))[-1]
    times = np.array([[-1, -1], [j, -1], [j, j]])
    y = np.zeros(680, dtype=bool)
    logs = np.zeros((3, 7, 680), bool)
    for index, log in enumerate(logs):
        assert not log[0].any()
        log[1] = mask
        if index == 2:
            log[1, j + 5 : j + 7] = True
        log[3, :676] = log[1, :676]
        if index == 1:
            log[3, j] = False
        log[5] = log[3]
        if index == 2:
            log[5, j] = False
        log[6] = log[5]
    result = score.measure(times, logs, logs, y, y, phase, 0)
    assert np.array_equal(result, audit.inspect(times, logs, logs, y, y, mask))
    assert result[2, ID["online"]] == (j < 675)
    assert result[2, ID["delivered"]] == (j <= 675)
    assert result[2, ID["false_used"]] == (j <= 675)
    assert result[1, ID["false_used"]] == 0
    for column, t in ((1, 0), (3, j), (4, j), (5, j), (6, j)):
        corrupt = logs.copy()
        corrupt[1, column, t] ^= True
        with pytest.raises(RuntimeError):
            score.measure(times, corrupt, logs, y, y, phase, 0)
        with pytest.raises(ValueError):
            audit.inspect(times, corrupt, logs, y, y, mask)


def test_wrong_path_at_unmodified_position_is_rejected():
    fake = np.zeros((7, 7, 680), bool)
    fake[0, 1, [0, 5, 6]] = True
    fake[1::2, 1] = fake[0, 1]
    fake[1, 1, 6] = False
    fake[1, 1, 10] = True
    solo, add, removed = audit.addresses(fake)
    assert solo.tolist() == [[-1, -1], [0, -1], [0, 0], [5, -1], [5, 5], [6, -1], [6, 6]]
    actual, count = score.subsequent(fake)
    assert (
        np.array_equal(actual, add)
        and add.tolist() == [[0, 5], [0, 10], [5, 6]]
        and removed == count == 1
    )
    body = np.zeros((3, score.SIZE), dtype=np.uint8)
    body[:, :4] = (add + 1).astype("<u2").view("u1")
    assert np.array_equal(score.unpack(body.tobytes(), add)[0], add)
    body[1, 2] = 7
    with pytest.raises(RuntimeError, match="unreachable"):
        score.unpack(body.tobytes(), add)


@pytest.mark.parametrize("j,k", [(0, 5), (67, 200), (200, 205), (300, 560), (670, 675), (675, 677)])
def test_earliest_second_change(j, k):
    nominal = np.zeros((3, 7, 680), bool)
    nominal[0, 1, j] = True
    nominal[1, 1, [j, k]] = True
    branch = nominal[1:2].copy()
    positions = np.array([[j, k]])
    assert audit.compare_ancestors(positions, branch, nominal).tolist() == [k]
    last = min(k + 4, 679)
    branch[0, 0, last] = True
    with pytest.raises(ValueError):
        audit.compare_ancestors(positions, branch, nominal)
    branch[0, 0, last] = False
    if k < 675:
        branch[0, 0, k + 5] = True
        audit.compare_ancestors(positions, branch, nominal)
    if k >= 676:
        branch[0, 2, 0] = True
        with pytest.raises(ValueError):
            audit.compare_ancestors(positions, branch, nominal)


@pytest.mark.parametrize("p", [0, 0.02, 0.5, 0.79, 0.93, 0.99, 1.0])
def test_window_boundaries_and_streak_length(p):
    success = np.random.default_rng(74319).random((48, 680)) < p
    d, s, end = score.status(success)
    first, again, broken = audit.durations(success)
    assert np.array_equal(first, d) and np.array_equal(again, s)
    assert np.array_equal(np.minimum(broken, 681), end)
    string = np.where(success, "1", "0")
    streak = [max(map(len, "".join(row).split("1"))) for row in string]
    assert streak == score.run_lengths(success).tolist() == audit.longest(success).tolist()


@pytest.mark.parametrize("initial,late", [(20, 21), (20, 62), (20, 63), (41, 62), (42, 62), (43, 62)])
def test_exact_plateau(initial, late):
    row = np.zeros((1, 680), bool)
    if late == 21:
        row[0, 160:179] = True
    else:
        row[0, 160 + initial - 19 : 160 + late - 2] = True
    d, s, end = score.status(row)
    assert d[0, 0] == initial
    assert s[0, 0] == (late if late <= 62 else 0)
    assert end[0] == (201 if initial > 42 else 159 + late if late <= 62 else 341)
