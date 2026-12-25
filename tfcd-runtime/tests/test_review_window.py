"""The review decision can depend only on earlier settled reports and this first vote."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_review_window import bill, inputs, needs, paired_inputs, reconstruct, score
from check_single_fault import validate_times
from review_window_eval import (
    CUTS,
    GROUPS,
    SIZES,
    assess,
    collect,
    extremum,
    history,
    offset_plan,
    protect,
    settings,
    timely,
    witness,
)


def simulate(truth, wrong):
    settled = []
    used = 0
    for real in truth:
        first = real ^ (used == wrong)
        used += 1
        if first and all(settled[-3:]):
            settled.append(first)
            continue
        second = real ^ (used == wrong)
        used += 1
        if second == first:
            settled.append(first)
        else:
            settled.append(real ^ (used == wrong))
            used += 1
    return used, settled


@pytest.mark.parametrize("n", range(1, 9))
def test_every_error_on_short_fixed_histories(n):
    for truth in product([False, True], repeat=n):
        v = np.asarray(truth)
        prior = history(v)
        for s in SIZES:
            for claims in [v, ~v]:
                expected = [needs(s, x, v[:i]) for i, x in enumerate(claims)]
                assert np.array_equal(protect(claims, prior, s), expected)
        sites = np.arange(n)
        actual = np.tile(v, (n + 1, 1))
        guard = protect(v, prior, "3")
        saved = protect(~v, prior, "3")
        queries = np.ones_like(actual)
        peak, fees = extremum(queries, actual, sites, guard, saved)
        clean = simulate(truth, -1)
        assert clean == (bill(v), list(truth))
        everything = [simulate(truth, i) for i in range(clean[0])]
        assert peak == max(row[0] for row in everything)
        k = 0
        for i in range(n):
            cost, record = everything[k]
            assert fees[i] == cost
            assert (record == list(truth)) == bool(saved[i])
            if guard[i]:
                assert everything[k + 1] == (clean[0] + 1, list(truth))
            k += 1 + int(guard[i])


@pytest.mark.parametrize("group", list(GROUPS))
def test_schedule_and_cuts_have_two_implementations(group):
    for rep in range(GROUPS[group]):
        for i in [0, 7, 19]:
            cuts, mask = settings(group, rep, i)
            original = np.arange(680) % 2 == 0
            plan, times, truth = inputs(group, rep, i, original)
            assert np.array_equal(cuts, times)
            assert np.array_equal(mask, plan)
            assert np.array_equal(
                truth, original ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1)
            )
            if group == "shifted":
                assert np.array_equal(mask, settings("fresh", rep, i)[1])
                assert (abs(cuts - CUTS) <= 20).all()
            if group == "gaps":
                assert set(np.diff(np.flatnonzero(mask))) == {1, 15}


def test_deadline_includes_42_but_excludes_43():
    ok = np.zeros((3, 680), bool)
    ok[0, 183:202] = True
    ok[1, 184:203] = True
    ok[2, 160:178] = True
    assert timely(ok, np.array(CUTS))[:, 0].tolist() == [True, False, False]


def test_unprotected_false_success_affects_rechecks_and_a_retained_answer():
    plan = np.zeros(680, bool)
    plan[::8] = True

    def play(flip):
        asked = plan.copy()
        wrong = 17
        for t in range(680):
            if asked[t] and ((t == wrong) ^ (t == flip)):
                asked[t + 1 : t + 17] = True
        return asked

    # This scheduled failure normally triggers 16 further queries.
    plan[17] = True
    sites = np.flatnonzero(play(-1))
    queries = np.stack([play(t) for t in [-1, *sites]])
    rows = np.zeros((len(queries), 3, 680), dtype="u1")
    rows[:, 1] = queries
    rows[:, 0, 17] = 1
    j = 1 + int(np.flatnonzero(sites == 17)[0])
    rows[j, 2, 0] = 1
    right = rows[:, 0] == 0
    idx, observed = validate_times(queries, right, plan, 0)
    zero = np.zeros(680, dtype="u1")
    totals, details, fees = assess(rows, zero, zero, np.array(CUTS))
    counts, matrix, cost, leaks = score(right, (rows[:, 2] == 0).sum(1), queries, observed, idx, CUTS)
    assert totals == counts and totals[2:5] == [1, 1, 0]
    assert np.array_equal(details, matrix)
    assert details[4, 2:4].tolist() == [1, 1] and not details[-1, 3]
    assert leaks == [j]
    assert np.array_equal(np.frombuffer(fees, dtype="<u2"), cost)
    assert cost[j - 1] == int(plan.sum()) < len(sites)


@pytest.mark.parametrize(
    "timely_count,extra,loss,ok",
    [(80, 25, 0, True), (79, 25, 0, False), (80, 26, 0, False), (80, 0, 1, False)],
)
def test_three_requirements_must_hold_in_each_schedule(timely_count, extra, loss, ok):
    rows = np.zeros((9, 5), int)
    rows[4, :] = [extra, 0, loss, loss, 0]
    assert collect([[100, timely_count, 0, 0, 0, 200]], [rows])["passed"] is ok


@pytest.mark.parametrize("group,n", [("pair", 64), ("fixed", 8)])
def test_two_gaps_and_equivalent_phase(group, n):
    original = np.zeros(680, bool)
    for rep in range(n):
        plan, times, y = paired_inputs(group, rep, original)
        cuts, q = offset_plan(group, rep)
        assert np.array_equal(q, plan) and np.array_equal(times, cuts)
        assert np.array_equal(np.flatnonzero(y[1:] != y[:-1]) + 1, cuts)
        if group == "fixed":
            assert np.all(np.diff(np.flatnonzero(q)) == 8)
        else:
            for s in cuts:
                assert np.flatnonzero(plan[s - 1 : s + 23]).tolist() == [0, 8 + rep // 8, 16 + rep % 8]
    assert np.array_equal(offset_plan("pair", 0)[1], offset_plan("fixed", 0)[1])


def test_gap_bounds_include_both_extremes():
    spans = []
    for a, b, c in product(range(8), repeat=3):
        after = [t for t in [a, 8 + b, 16 + c] if t > a]
        spans.append(after[1] - a)
        assert after[0] - a <= 15
        if a == b == c:
            assert spans[-1] == 16
    assert (min(spans), max(spans), spans.count(23)) == (9, 23, 8)


@pytest.mark.parametrize("t,lag", [(0, None), (80, 4), (679, 1)])
def test_exact_replay_of_timing_witness_at_boundaries(t, lag):
    cuts, plan = offset_plan("fixed", 0)
    sites = np.union1d(np.flatnonzero(plan), [t])
    j = int(np.flatnonzero(sites == t)[0])
    values = np.ones((len(sites) + 1, 680), bool)
    values[:, t] = False
    if lag:
        values[:, sites[j - lag]] = False
    values[j + 1, cuts[-1] : cuts[-1] + 24] = False
    kept = np.full(len(values), 680)
    event = witness(values, kept, cuts, j + 1, history(values[0, sites])[j], t, plan)
    assert event["lag"] == lag
    assert event["fault"][-1] == 0
    assert dict(founder=200, **event) == reconstruct(0, sites, j + 1, plan, values, cuts, kept)
