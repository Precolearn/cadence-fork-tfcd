"""Exact finite-tree references for the reported risk through one erroneous ballot."""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ballot_risk_eval import (
    PERSON,
    RATES,
    SCALE,
    D,
    all_rates,
    envelope,
    events,
    joint,
    person,
)
from check_ballot_risk import aggregate, bounds, ledger, rates, summarize
from check_single_fault import validate_times
from rotation_eval import clock


def brute(clean, prices, damage, rate):
    # Exhaust all choices of where to risk a first error. After that error, no error
    # minimizes unaccounted mass and full hazard maximizes it.
    p = Fraction(rate, D)
    q = 1 - p
    low = high = Fraction(0)
    iid = [Fraction(0), Fraction(0)]
    for allow in product([0, 1], repeat=len(prices)):
        no_error = Fraction(1)
        known = possible = Fraction(0)
        for k, (total, harm, enabled) in enumerate(zip(prices, damage, allow, strict=True), 1):
            if enabled:
                chance = no_error * p
                survivor = q ** (total - k)
                known += chance * harm
                possible += chance * (1 - (not harm) * survivor)
                if all(allow):
                    iid[0] += chance * harm * survivor
                    iid[1] += chance * (1 - (not harm) * survivor)
                no_error *= q
        low = max(low, known + no_error * clean)
        high = max(high, possible + no_error * clean)
        if all(allow):
            iid[0] += no_error * clean
            iid[1] += no_error * clean

    def rounded(f, ceil):
        n, r = divmod(f.numerator * PERSON, f.denominator)
        return n + int(bool(ceil and r))

    return tuple(rounded(x, k % 2) for k, x in enumerate([*iid, low, high]))


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("p", [0, 137, 10000, 500000, D])
def test_all_short_adaptive_trees(n, p):
    for lost in product([True, False], repeat=n + 1):
        clean, harm = lost[0], lost[1:]
        for left in product([0, 1, 2], repeat=n):
            prices = [k + tail for k, tail in enumerate(left, 1)]
            expected = brute(clean, prices, harm, p)
            assert person(clean, prices, harm, p) == expected
            assert bounds(clean, list(zip(prices, harm, strict=True)), p) == expected


def test_skipping_a_nonfatal_early_error_can_raise_risk():
    result = person(False, [1, 2], [False, True], D // 2)
    assert result == (PERSON // 4, PERSON // 4, PERSON // 2, PERSON // 2)


def test_exact_branch_lengths_matter():
    harmless = [False, False]
    a = person(False, [2, 2], harmless, D // 2)
    b = person(False, [3, 3], harmless, D // 2)
    assert b[1] > a[1]
    with pytest.raises(RuntimeError, match="event tree"):
        person(False, [2, 1], harmless, 0)
    assert envelope([], []) is None
    assert summarize([]) is None


def test_worst_case_uses_the_same_phase_order_and_empty_groups_have_no_threshold():
    values = [all_rates(True, (1,), (True,)), all_rates(False, (1,), (False,))]
    assert joint(values) == aggregate(values) == [[SCALE] * 4] * len(RATES)
    data = [joint(values)] * 10
    result = envelope(data, [1, 2, 8, 9])
    assert result == summarize([(i, data[i]) for i in [1, 2, 8, 9]])
    assert result["highest_ppm"] == [[None] * 3] * 2
    assert result["bounds"][0][0] == [SCALE, 0, 1]


@pytest.mark.parametrize("case", range(4))
def test_first_and_second_errors_are_distinct(case):
    cuts, plan = clock(0, 0)

    def trajectory(fault):
        q = plan.astype(bool)
        good = np.ones(680, bool)
        good[160] = False
        if case & 1:
            good[300:342] = False
        for i in range(680):
            if q[i] and (bool(good[i]) == (i == fault)):
                q[i + 1 : i + 17] = True
        return q, good

    sites = np.flatnonzero(trajectory(-1)[0])
    q, right = np.stack([trajectory(t) for t in [-1, *sites]]).transpose(1, 0, 2)
    sites, shown = validate_times(q, right, plan.astype(bool), 0)
    held = np.ones_like(right)
    k = int(np.flatnonzero(sites == 160)[0])
    if case & 2:
        held[k + 1, 0] = False
    target = np.ones(680, bool)
    raw = np.stack([right, q, held], axis=1)
    clean, lengths, harm, cost = events(raw, target, target, cuts, plan)
    base, slots, actual = ledger(q, shown, sites, right, held.sum(1), cuts, plan.astype(bool))
    assert base == clean and slots == tuple(zip(lengths, harm, strict=True)) and cost == actual
    assert lengths[k] < len(slots) and lengths[k + 1] == len(slots) + 1
    assert harm[k] == bool(case) and harm[k + 1] == bool(case & 1)
    assert all_rates(clean, lengths, harm) == rates(base, slots)
