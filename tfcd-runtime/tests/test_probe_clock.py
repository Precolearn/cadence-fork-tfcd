"""Exercise deadlines on both sides of each offset and the limits of an audit certificate."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_probe_bound import enumerate_plans
from check_probe_clock import delivered
from probe_clock_eval import FAULTS, WORLDS, issue, observe, profile, schedule, worlds


def test_fixed_quota_and_exhaustive_timing_check():
    equalities, counts = enumerate_plans()
    assert len(equalities) == 392 and counts["schedules"] == 19683
    assert counts["feasible_by_budget"][:7] == [0] * 6 + [1680]
    assert counts["worst_inclusive_step"] == 23
    for first in range(40):
        active = schedule(120, 6)
        queries = np.arange(1, 120, 2)[first : first + 9]
        assert [int(s[queries].sum()) for s in active] == [3, 3, 3]


def test_one_wrong_reply_at_any_position_even_at_the_last_allowed_step():
    for start, b, fault in product(range(18, 42), range(2), (-1, 0, 1, 2)):
        truth = np.arange(80) >= start
        slots = np.flatnonzero(schedule(80, 6)[b])
        since = slots[slots >= start]
        seen = truth.copy()
        if fault >= 0:
            seen[since[fault]] = False
        state = profile(slots, 80, seen, "clean")[1]
        assert not state[:start].any()
        assert state[start + 22 :].all()
        # A late verification cannot be used at arrival, even on the deadline.
        if fault == 0:
            assert not state[since[2] + 4] and state[since[2] + 5]


def test_two_possible_truths_in_sparse_schedule_and_violation_after_two_bad_replies():
    n = 60
    fixed = np.zeros(n, dtype=bool)
    flipped = np.arange(n) >= 2
    first = fixed.copy()
    first[17] = True
    second = flipped.copy()
    second[9] = False
    sparse = np.flatnonzero(schedule(n, 8)[0])
    through_cut = sparse[sparse + 5 <= 25]
    assert through_cut.tolist() == [1, 9, 17]
    assert np.array_equal(first[through_cut], second[through_cut])
    assert not np.array_equal(first[sparse], second[sparse])
    dense = np.flatnonzero(schedule(n, 6)[0])
    supported = profile(dense, n, fixed, "one_fault")[1]
    failed = profile(dense, n, fixed, "burst")[1]
    assert not supported.any() and failed[12:].all()


@pytest.mark.parametrize("world", WORLDS)
def test_auditor_never_observes_changed_feedback_too_early(world):
    n = 91
    phase = (np.arange(n) >= 21) & (np.arange(n) < 65)
    fixed = np.arange(n) % 2
    actual, reported, state = worlds(fixed, fixed ^ phase, np.arange(n) % 30 + 1, world)
    if world == "stale":
        assert np.array_equal(fixed, reported) and np.any(actual != reported)
    for fault in FAULTS:
        observed, results = observe(phase, state, world, [7, 24], fault)
        raw, history = delivered(phase, [7, 24], world, fault)
        assert np.array_equal(raw, results) and np.array_equal(history, observed)
        baseline = observe(np.zeros_like(phase), np.zeros_like(state), world, [7, 24], fault)[0]
        assert np.array_equal(observed[:, :, :26], baseline[:, :, :26])


def test_ideal_ceiling_never_enters_a_real_choice():
    r = np.random.default_rng(90)
    c, m, base, fresh, sparse, labels, correct = r.integers(2, size=(7, 89))
    flags = r.integers(2, size=(4, 2, 89)).astype(bool)

    def ask(y):
        return issue(c, m, (base, fresh, sparse), labels, flags, y)

    before = ask(correct)
    after = ask(correct ^ 1)
    for i in range(len(before)):
        if i in (10, 15, 20, 25):
            backup = sparse if i == 15 else fresh
            assert np.array_equal(before[i] == correct, (c == correct) | (backup == correct))
        else:
            assert np.array_equal(before[i], after[i])
