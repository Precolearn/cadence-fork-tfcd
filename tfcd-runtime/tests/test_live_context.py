"""Policy clocks, attainable score sets and path floors on tiny live menus."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_live_context as other
import live_context_scores as study


@pytest.mark.parametrize("length", range(1, 7))
@pytest.mark.parametrize("protect", [False, True])
def test_restricted_switches_against_complete_enumeration(length, protect):
    r = np.random.default_rng([14571, length])
    for _ in range(9):
        menu = r.integers(0, 2, size=(length, 3))
        gains = (menu - menu[:, 1:2]).tolist()
        totals = [0] * len(study.BUDGETS)
        for path in itertools.product(range(3), repeat=length):
            switches = sum(p != q for p, q in itertools.pairwise(path))
            net = 0
            for t, k in enumerate(path):
                net += gains[t][k]
                if protect and net < -1:
                    break
            else:
                for j, cap in enumerate(study.BUDGETS):
                    if cap >= switches:
                        totals[j] = max(totals[j], net)
        assert study.best_path(gains, protect) == totals
        assert other.bit_limits(gains, protect) == totals


@pytest.mark.parametrize("window", [0, 16])
@pytest.mark.parametrize("lag", [1, 5])
@pytest.mark.parametrize("personal", [True, False])
def test_same_decision_until_receipt(window, lag, personal):
    r = np.random.default_rng([62, lag])
    reports = r.integers(0, 2, size=(99, 6))
    ids = r.integers(0, 4, size=99)

    def choose(data):
        a = list(study.leaders(data.tolist(), ids.tolist(), lag, personal, window))
        assert a == other.ranking(data, ids, lag, not personal, bool(window)).tolist()
        return a

    unchanged = choose(reports)
    for j in (56, 60, 64, 87, 98):
        amended = reports.copy()
        amended[j:] = 1 - amended[j:]
        stop = max(0, j + lag - 60)
        assert choose(amended)[:stop] == unchanged[:stop]


@pytest.mark.parametrize("lag", [1, 5])
@pytest.mark.parametrize("rule", study.SAFETY)
def test_reprice_with_only_same_person_history(lag, rule):
    for outcomes in itertools.product((1, 0, -1), repeat=6):
        owners = [0, 1, 1, 0, 0, 1]
        actual = study.account(outcomes, owners, lag, rule)
        assert actual == other.reprice(outcomes, owners, lag, rule)
        if rule != "open":
            for j, p in enumerate(owners):
                assert sum(actual[t] for t in range(j + 1) if owners[t] == p) >= -1


def test_cannot_loan_one_person_another_credit():
    values = [1, 1, -1, -1]
    assert study.account(values, [0, 0, 1, 1], 1, "one") == [1, 1, -1, 0]
    assert study.account(values, [0, 0, 0, 0], 1, "one") == values
    assert study.account([-1, -1], [1, 1], 5, "one") == [-1, 0]


def test_restoring_a_credit_and_spending_it_again():
    assert study.account([1, -1, 1], [0] * 3, 1, "first") == [1, -1, 0]
    assert study.account([1, -1, 1], [0] * 3, 1, "one") == [1, -1, 1]
    assert study.account([1, -1, 1], [0] * 3, 5, "one") == [1, 0, 0]


def test_tied_candidates_require_three_arrived_errors():
    # Without pre-existing evidence, a tie stays with D until a three-error gap.
    ids = [1] * 66
    reports = [[0, 0, 0] for _ in ids]
    for j in range(60, 66):
        reports[j] = [1, 0, 0]
    assert list(study.leaders(reports, ids, 1, True, 0)) == [0, 0, 0, 1, 1, 1]
    assert list(study.leaders(reports, ids, 5, True, 0)) == [0] * 6


def test_snapshot_and_person_selection_are_different():
    # Single fixed choice across people gains at most 0, one per person can gain 2.
    rows = [(1, 0), (-1, 0)] * 2
    limits = study.ceilings(rows, [1, 2, 1, 2], False)
    assert limits[0] == limits[2] == 0
    assert limits[7] == limits[12] == 2


def test_two_possible_grades_of_same_actions():
    for home, issued, y in itertools.product((0, 1), repeat=3):
        observed = home == y
        assert (observed == (issued == home)) == (issued == y)
        if issued != home:
            assert observed != (issued == y)
