"""A paid review sees the last actual audit and the next planned query only."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_silence import classify, fresh, price, recount, schedule_after
from check_single_fault import validate_times
from review_window_eval import history
from silence_eval import FRESH, challenge
from silence_scores import guards, next_planned, single


def test_repeating_any_two_offsets_achieves_the_cyclic_lower_bound():
    # Each phase occurs once with each sign in the sum of two-gap distances.
    for period in range(1, 5):
        for p in product(range(8), repeat=period):
            gaps = [16 + p[(i + 2) % period] - p[i] for i in range(period)]
            assert sum(gaps) == 16 * period and min(gaps) >= 9 and max(gaps) <= 23
            assert (max(gaps) == 16) == all(p[i] == p[(i + 2) % period] for i in range(period))


@pytest.mark.parametrize("group", list(FRESH))
def test_all_schedules_predict_the_same_four_cuts_for_each_founder(group):
    bits = np.arange(680) % 2 == 1
    for i in range(20):
        known = challenge("random", 0, i)[0]
        for r in range(FRESH[group]):
            cuts, mask = challenge(group, r, i)
            q, c, y = fresh(group, r, i, bits)
            assert np.array_equal(known, cuts)
            assert np.array_equal(cuts, c) and np.array_equal(mask, q)
            assert np.array_equal(np.flatnonzero((y ^ bits)[1:] != (y ^ bits)[:-1]) + 1, cuts)
            if group == "alternating":
                at = np.flatnonzero(mask)
                assert np.all(at[2:] - at[:-2] == 16)
            if group == "crowded":
                at = np.flatnonzero(mask)
                assert set(at[2:] - at[:-2]) == {9, 23}


def test_planned_future_ignores_an_extra_check_and_handles_both_edges():
    plan = np.zeros(680, bool)
    plan[[0, 8, 23, 679]] = True
    expected = next_planned(plan)
    assert np.array_equal(expected, schedule_after(plan))
    assert expected[[0, 7, 8, 9, 23, 679]].tolist() == [8, 8, 23, 23, 679, 680]
    assert price(plan, plan, expected) == 7
    actual = plan.copy()
    actual[[6, 7]] = True
    assert not plan[6] and expected[6] == 8
    assert expected[8] - 7 == 16
    assert price(actual, actual, expected) == 8


@pytest.mark.parametrize("gap", [2, 16, 22, 23])
def test_claim_needs_only_previous_audits(gap):
    for seq in product([True, False], repeat=8):
        answer = np.array(seq)
        earlier = history(answer)
        far = np.full(8, gap >= 23)
        for observed in [answer, ~answer]:
            reflected = guards(observed, earlier, far)
            for j, value in enumerate(observed):
                assert reflected[:, j].tolist() == classify(value, seq[:j], gap)
        if all(seq):
            assert reflected[4].all()
            assert guards(answer, earlier, far)[4].all() == (gap == 23)


@pytest.mark.parametrize("seed", range(5))
def test_tallies_include_unprotected_faults_that_reschedule_the_next_audit(seed):
    cuts, mask = challenge("random", seed, 3)
    planned = mask.astype(bool)
    rng = np.random.default_rng(seed)
    y = rng.integers(2, size=680)
    baseline = rng.random(680) > 0.045

    def run(error):
        asked = planned.copy()
        correct = baseline.copy()
        if error >= 0:
            correct[error + 1 :] = rng.random(679 - error) > 0.1
        for j in range(680):
            if asked[j] and (bool(correct[j]) == (j == error)):
                asked[j + 1 : j + 17] = True
        return asked, correct

    sites = np.flatnonzero(run(-1)[0])
    queries, right = np.stack([run(t) for t in [-1, *sites]]).transpose(1, 0, 2)
    idx, judged = validate_times(queries, right, planned, 0)
    held = rng.integers(2, size=queries.shape)
    rows = np.stack([y ^ (~right), queries, held], axis=1)
    n, h, table, peak, fees = single(rows, y, y, planned, cuts)
    hits, truth, worst, cost, loss = recount(
        planned, cuts, idx, right, queries, judged, (held == y).sum(1)
    )
    assert len(sites) == n and h == hits
    assert peak == worst and table[4, 3] == len(loss)
    assert np.array_equal(np.frombuffer(fees, dtype="<u2"), cost)
    assert np.array_equal(table, truth)
    assert not table[-1, 1:].any()
