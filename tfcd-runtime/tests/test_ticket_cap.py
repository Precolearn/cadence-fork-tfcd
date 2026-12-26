"""Rebuild a capped trace one tick at a time, including queued reports at the horizon."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_ticket_cap as audit
import ticket_cap_scores as score
from ticket_cap_eval import flips, matches, positions


def simulate(phase, fault, errors=()):
    row = np.zeros((8, 680), bool)
    y = np.zeros(680, bool)
    y[list(errors)] = True
    until = -1
    queue = []
    count = 0
    for t in range(680):
        if count < 232 and t <= 675 and (t < 64 or t % 4 == phase or t <= until):
            row[1, t] = True
            count += 1
            queue.append((t, t + (8 if t == fault else 4)))
        j = t - 4
        if j >= 0 and row[1, j] and (j == fault or y[j]):
            row[4, t] = True
        if fault >= 0 and t == fault + 8 and y[fault]:
            row[4, t] = True
        if row[4, t]:
            until = t + 3
        writes = 0
        while queue and queue[0][1] <= t:
            i, _ = queue.pop(0)
            row[3, i] = True
            writes += 1
        for bit in range(3):
            row[5 + bit, t] = (writes >> bit) & 1
    return row, y, len(queue)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("where", [-1, 0, 31, 63, 671, 672])
def test_clock_and_pending(phase, where):
    j = where if where < 64 else where - (where - phase) % 4
    row, y, pending = simulate(phase, j, [2, 11, 50, 61])
    q, c, last, skip, burst, hold, remaining = audit.trace(
        row[None], np.array([j]), phase, y, np.zeros(680, bool)
    )[0]
    got = score.tail(row[None], phase)
    assert [last, skip] == [int(a[0]) for a in got]
    assert c == score.ticket_count(q, j) and remaining == pending
    assert hold == 680 and burst <= 5
    assert pending == 0 if j < 672 else pending > 0


@pytest.mark.parametrize("j", [671, 672, 673, 674, 675])
def test_no_retry_after_last_resolvable_origin(j):
    row, y, count = simulate(j % 4, j)
    q, c, _, _, _, _, pending = audit.trace(row[None], np.array([j]), j % 4, y, y)[0]
    assert c - q * 3 == (2 if j == 671 else 0)
    assert pending == count == int(j > 671)


@pytest.mark.parametrize("phase", range(4))
def test_dense_alarm_censoring(phase):
    row, y, _ = simulate(phase, 7, range(680))
    last, skip = score.tail(row[None], phase)
    assert last[0] == 231 and skip[0] == 232
    q, c, _, _, peak, _, _ = audit.trace(row[None], np.array([7]), phase, y, y)[0]
    assert q == 232 and c == 698 and peak == 5
    # Make the extra request successful so it cannot trip the missing-alarm check first.
    row[1, 232] = True
    y[232] = False
    with pytest.raises(RuntimeError, match="cap"):
        score.tail(row[None], phase)
    with pytest.raises(ValueError, match="schedule"):
        audit.trace(row[None], np.array([7]), phase, y, y)


@pytest.mark.parametrize("channel,site", [(1, 67), (3, 40), (4, 44), (5, 47), (6, 48), (7, 46), (1, 678)])
def test_reject_clock_or_fifo_corruption(channel, site):
    row, y, _ = simulate(2, 40, [40])
    row[channel, site] ^= True
    with pytest.raises(ValueError):
        audit.trace(row[None], np.array([40]), 2, y, y)


def test_last_window_and_one_error():
    rows = np.zeros((2, 8, 680), bool)
    rows[:, 1, 670] = True
    rows[1, 0, 661:] = True
    base = np.zeros(680, bool)
    target = score.fifth(np.packbits(rows, bitorder="little").tobytes(), base, base)
    assert target == [[0, 1, 670, 680, 0], [40, 1, 670, 680, 0]]


def test_finer_cut_class_has_newly_exposed_step():
    rows = np.zeros((2, 8, 680), bool)
    rows[:, 1, ::4] = True
    rows[1, 1, 162] = True
    layouts = positions()
    bits = np.packbits(flips(layouts), axis=1, bitorder="little")
    encoded = np.packbits(rows, bitorder="little").tobytes()
    k = np.flatnonzero(layouts[:, 0] == 161)[0]
    coarse = matches(encoded[:680], k, bits)
    narrow = matches(encoded, k, bits)
    assert np.all(~narrow | coarse)
    assert coarse.sum() == 2 * narrow.sum() > 0
