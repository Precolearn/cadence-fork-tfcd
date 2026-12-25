"""Ensure the shortened replay preserves all possible damage and first-vote bills."""

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_independent_cuts import LABELS, charge, check_phase, labels, reduced, summarize, sync
from independent_cuts_eval import COUNT, PHASES, flips, positions
from independent_cuts_scores import FIELDS, phase_result, read, score, select
from rotation_eval import clock
from rotation_scores import inspect


def test_cartesian_grid_includes_every_combination_once():
    assert PHASES == (0, 3, 7) and COUNT == 8**4
    starts = positions()
    changes = flips(starts)
    base = np.zeros(680, bool)
    assert len(set(map(tuple, starts))) == len(starts) == COUNT
    for n in range(COUNT):
        cuts, expected = labels(n, base)
        assert cuts == starts[n].tolist()
        assert np.array_equal(changes[n], expected)
    for s in range(8):
        assert np.array_equal(clock(0, s)[0], starts[sync(s)])


def family(phase, failures, change):
    target = np.ones(680, bool)
    plan = np.arange(680) % 8 == phase
    start = 160 + phase
    broken = {start + j for j in failures}

    def run(fault):
        asked = plan.copy()
        right = target.copy()
        keep = target.copy()
        for t in broken:
            right[t] = False
        if fault == start and change & 1:
            right[start + 1 : start + 30] = False
        if fault == start and change & 2:
            keep[0] = False
        if change & 4:
            right[416:464] = False
        for t in range(680):
            if asked[t] and bool(right[t]) == (t == fault):
                asked[t + 1 : t + 17] = True
        return np.stack([right, asked, keep])

    points = np.flatnonzero(run(-1)[1])
    batch = np.stack([run(t) for t in [-1, *points]])
    return batch, plan, target


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("failed", [(), (0,), (0, 3), (0, 4), (0, 1, 2, 3, 4, 5), (0, 4, 8, 16)])
@pytest.mark.parametrize("change", [0, 1, 2, 3, 5])
def test_full_and_reduced_costs_and_outcomes(phase, failed, change):
    batch, plan, y = family(phase, failed, change)
    cuts = np.array([160, 296, 416, 560]) + phase
    sites, guard, missed = select(batch[0], y)
    old, prices, example = inspect(batch, y, y, cuts, plan)
    raw = np.packbits(batch, axis=2, bitorder="little").tobytes()
    group = reduced(raw, y, plan)
    assert np.array_equal(group, batch[np.r_[True, missed]])
    values, bills, events = score(group, y, y, cuts, sites, guard, missed)
    actual, _, times, fees, peak, extra = charge(group, y, plan)
    row, ex = summarize(group, actual, times, fees, peak, extra, cuts, y)
    assert values == row
    assert bills == prices == fees.astype("<u2").tobytes()
    assert ex == events == example
    assert values[0:2] == [old[0], old[12]]
    assert values[3:9] == [old[1], *old[13:16], old[2], old[3]]
    assert values[9] == int(bool(change & 2) and bool(failed))
    if change == 0:
        assert times.tolist() == [
            160 + phase + j for k, j in enumerate(failed) if not k or j - failed[k - 1] > 3
        ]


def test_missing_displaced_exposure_or_wrong_schedule_rejected():
    batch, plan, y = family(0, (0, 4), 3)
    raw = np.packbits(batch, axis=2, bitorder="little").tobytes()
    group = reduced(raw, y, plan)
    with pytest.raises(ValueError, match="missing"):
        charge(group[:2], y, plan)
    broken = group.copy()
    broken[1, 0, 120] ^= True
    with pytest.raises(ValueError, match="before observation"):
        charge(broken, y, plan)
    broken = group.copy()
    broken[1, 1, 201] ^= True
    with pytest.raises(ValueError, match="clock"):
        charge(broken, y, plan)
    with pytest.raises(RuntimeError, match="incomplete"):
        read(io.BytesIO(raw[:-1]), hashlib.sha256(), len(batch))
    with pytest.raises(ValueError, match="extra"):
        reduced(raw + b"x", y, plan)


def test_one_late_case_or_one_lost_readout_blocks_joint_result():
    assert FIELDS == LABELS
    data = np.zeros((20, COUNT, len(FIELDS)), int)
    data[:, :, 0] = 100
    data[:, :, 1] = 25
    data[:, :, 7] = 42
    data[5, 8, 1] = 26
    data[10, 16, 3] = 1
    data[19, 4095, 5:7] = 1
    data[19, 4095, 9] = 42
    result = phase_result(data, {})
    assert result == check_phase(data.tolist(), {})
    assert result["passed"] == COUNT - 3
    assert result["totals"][-1] == 42
    assert result["counts"] == dict(clean=1, hurt=1, budget=1)
    which = np.unpackbits(np.frombuffer(bytes.fromhex(result["mask"]), dtype="u1"), bitorder="little")
    assert np.flatnonzero(~which.astype(bool)).tolist() == [8, 16, 4095]
