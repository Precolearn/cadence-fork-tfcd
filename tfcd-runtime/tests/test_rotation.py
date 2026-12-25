"""Freeze the full set of phases and verify the complete single-fault comparison."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_rotation import KEYS, assess, construct, deadlines
from check_single_fault import validate_times
from rotation_eval import clock
from rotation_scores import FIELDS, first, inspect, judge
from silence_scores import next_planned


@pytest.mark.parametrize("a", range(8))
def test_rotating_cuts_never_depend_on_audit_offset(a):
    original = np.zeros((20, 680), bool)
    for b in range(8):
        phase = 8 * a + b
        seen = []
        for shift in range(8):
            times, mask = clock(phase, shift)
            cuts, plan, y = construct(phase, shift, original)
            assert np.array_equal(times, cuts)
            assert np.array_equal(mask, plan)
            assert np.array_equal(np.flatnonzero(y[0, 1:] != y[0, :-1]) + 1, times)
            assert np.array_equal(np.flatnonzero(mask)[::2] % 8, np.full(43, a))
            assert np.array_equal(np.flatnonzero(mask)[1::2] % 8, np.full(42, b))
            if not shift:
                assert times.tolist() == [160, 300, 420, 560]
            seen.append(times % 8)
            rng = np.random.default_rng([444, phase, shift])
            actual = plan | (rng.random(680) < 0.1)
            sites = np.flatnonzero(actual)
            assert (next_planned(plan)[sites] - np.r_[-1, sites[:-1]] <= 16).all()
        assert np.array_equal(np.sort(seen, axis=0), np.tile(np.arange(8)[:, None], (1, 4)))


def test_exact_windows_and_missing_recovery():
    right = np.zeros((5, 680), bool)
    cuts, _ = clock(7, 7)
    t = cuts[0]
    for row, n in enumerate([20, 21, 41, 42, 43]):
        right[row, t + n - 19 : t + n] = True
    found = first(right, cuts)
    assert np.array_equal(found, deadlines(right, cuts))
    assert found[:, 0].tolist() == [20, 21, 41, 42, 0]
    assert not found[:, 1:].any()


@pytest.mark.parametrize("skip", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("row", [0, 7])
def test_first_negative_can_be_missed_before_any_detected_failure(skip, row):
    cuts, mask = clock(row, 1)
    plan = mask.astype(bool)
    t = int(np.flatnonzero(plan & (np.arange(680) >= cuts[0]))[0])

    def path(fault):
        q = plan.copy()
        good = np.ones(680, bool)
        good[t] = False
        if fault == t and skip & 1:
            good[t + 1 : t + 26] = False
        if skip == 4:
            good[cuts[1] : cuts[1] + 42] = False
        for tick in range(680):
            if q[tick] and (bool(good[tick]) == (tick == fault)):
                q[tick + 1 : tick + 17] = True
        return q, good

    sites = np.flatnonzero(path(-1)[0])
    asked, right = np.stack([path(v) for v in [-1, *sites]]).transpose(1, 0, 2)
    k = 1 + int(np.flatnonzero(sites == t)[0])
    kept = np.ones_like(asked)
    if skip & 2:
        kept[k, 10] = False
    target = np.ones(680, bool)
    before = inspect(np.stack([right, asked, kept], axis=1), target, target, cuts, mask)
    index, observed = validate_times(asked, right, plan, 0)
    data, cost, examples = assess(right, asked, kept.sum(1), plan, cuts, index, observed)
    assert before == (data, cost, {k: e for k, (_, e) in examples.items()})
    assert set(examples) == {
        key for key, flag in [("late", skip & 1), ("hold", skip & 2), ("clean", skip == 4)] if flag
    }
    assert data[15] == int(skip in (1, 2, 3))
    assert data[1] == int(skip == 4)


@pytest.mark.parametrize(
    "late,loss,paid,ok", [(0, 0, 25, True), (1, 0, 0, False), (0, 1, 0, False), (0, 0, 26, False)]
)
def test_budget_and_both_vetoes(late, loss, paid, ok):
    assert FIELDS == KEYS
    record = dict.fromkeys(KEYS, 0)
    record.update(sites=100, clean_late=late, recent_either=loss, recent_extra=paid)
    assert judge(list(record.values())) is ok
