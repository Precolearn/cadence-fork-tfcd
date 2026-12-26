"""Challenge periodic reservations, final-epoch scoring and original-context retention."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_reserved_rounds as audit
import reserved_rounds_scores as score
from reserved_rounds_eval import TRIALS, WIDTH, arrangement

from tfcd.artifacts import fixture


def simulate(phase, fault, arm, errors=()):
    row = np.zeros((8, 680), bool)
    y = np.zeros(680, bool)
    y[list(errors)] = True
    dense = 64 if arm in "AB" else 32
    reserved = {j for j in range(676) if j < dense or j % 4 == phase}
    until = -1
    queue = []
    count = 0
    for t in range(680):
        required = t in reserved
        reserved.discard(t)
        later = len(reserved) if arm in "BD" else 0
        if count + later < 232 and t <= 675 and (required or t <= until):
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


@pytest.mark.parametrize("arm", list("ABCD"))
@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("fault", [-1, 9])
def test_rebuild(arm, phase, fault):
    row, truth, n = simulate(phase, fault, arm, range(680))
    ids = np.array([fault])
    dense = 64 if arm in "AB" else 32
    q, charge, last, lost, pending, peak = score.schedule(row[None], ids, phase, arm)
    got = audit.trace(row[None], ids, phase, truth, truth, dense=dense, reserve=arm in "BD")[0]
    assert (q[0], charge[0], last[0], peak[0], pending[0]) == (*got[:3], got[4], n)
    assert (lost[0] == 0) == (arm in "BD")
    assert q[0] == 232 and int(charge[0]) == 696 + 2 * int(fault >= 0)
    assert pending[0] == got[6]
    row[1, 672 + phase] ^= True
    with pytest.raises(RuntimeError):
        score.schedule(row[None], ids, phase, arm)


@pytest.mark.parametrize("late", [None, 636, 640, 644])
@pytest.mark.parametrize("offset", [20, 36, 40, 41, 42, 43])
def test_deadline(late, offset):
    y = np.zeros(680, bool)
    a = np.zeros((2, 680), bool)
    point = late or 636
    a[0, point : point + offset - 19] = True
    a[1, 678:] = True
    got, miss, dips = score.evaluate(a, y, late)
    assert np.array_equal(np.vstack((got, miss, dips)), audit.times(a, y, late))
    assert (got[-1, 0] == offset) == (late is not None and offset <= min(42, 680 - point))
    assert dips[1] == 1 and not miss[1]
    if late is None:
        assert not miss[0] and bool(dips[0]) == (offset > 20)


@pytest.mark.parametrize("phase", range(4))
def test_held_pending(phase):
    where = 672 + phase
    row, truth, n = simulate(phase, where, "D")
    ids = np.array([where])
    assert n == 1 and score.schedule(row[None], ids, phase, "D")[4][0] == 1
    row[3, where] = True
    with pytest.raises(RuntimeError):
        score.schedule(row[None], ids, phase, "D")
    with pytest.raises(ValueError):
        audit.trace(row[None], ids, phase, truth, truth, dense=32, reserve=True)


def test_unalignable_recall():
    row, _y, _ = simulate(1, -1, "D")
    packed = np.zeros((9, 680), "u1")
    packed[:8] = row
    packed[8, 23] = 1
    raw = np.packbits(packed, bitorder="little").tobytes() + bytes([0, 0])
    assert len(raw) == WIDTH
    a, ctx = audit.unpack(raw)
    assert np.array_equal(a[0], packed) and not ctx.any()
    assert np.count_nonzero(a[0, 2] ^ a[0, 8]) == 1


def test_order_and_driver():
    assert len(TRIALS) == len(set(TRIALS)) == 1280
    _, _, y = fixture()
    for late in [None, 636, 640, 644]:
        for arm in "ABCD":
            raw = arrangement(65, late, arm)
            schedule = np.frombuffer(raw[-680:], "u1")
            expected = 64 if arm in "AB" else 32
            assert schedule[:expected].all() and not schedule[expected]
            assert schedule[:676].sum() == (217 if expected == 64 else 193)
            before = arrangement(65, None, arm)
            assert sum(x != z for x, z in zip(before, raw, strict=True)) == (
                len(y[5]) - late if late else 0
            )
