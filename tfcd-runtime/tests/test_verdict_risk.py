"""Cross-check the collapsed audit tree against raw ballots and variable future queries."""

import sys
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_verdict_risk import cohort, full, probs, record
from verdict_risk_eval import DEN, UNIT, bounds, branch_types, combine, profile, risks, series


@pytest.mark.parametrize("p", [0, 1, 10, 100, 300, 10_000, 333_333, 500_000, 999_999, 1_000_000])
def test_local_worst_case_is_attained_with_independent_ballots(p):
    assert risks(p) == probs(p)[:3]
    assert 0 <= risks(p)[0] <= risks(p)[2] <= risks(p)[1] <= DEN


def category(ok, history):
    return 2 if not all(history[-3:]) else int(not ok)


def dataset(outcomes, failures):
    options = []
    for t, ok in enumerate(outcomes):
        tail = (False, True, True, True, False)[: (t * 2 + 1) % 6]
        report = (*outcomes[:t], not ok)
        kinds = [category(value, (*report, *tail[:i])) for i, value in enumerate(tail)]
        options.append(
            (category(ok, outcomes[:t]), tuple(kinds.count(k) for k in range(3)), failures[t + 1])
        )
    return failures[0], tuple(options)


def expand(p, outcomes, failures, mode, pessimistic):
    # Compute the result on the actual raw tree without a local error formula.
    @lru_cache(None)
    def ask(left, history, first):
        if not left:
            return Fraction(failures[0 if first is None else first + 1])
        good = left[0]

        def settle(result):
            if result == good:
                return ask(left[1:], (*history, result), first)
            if first is not None:
                return Fraction(pessimistic)
            index = len(history)
            after = (False, True, True, True, False)[: (index * 2 + 1) % 6]
            return ask(after, (*history, result), index)

        def ballot(votes):
            if len(votes) == 1 and (mode == "same" or (votes[0] and all(history[-3:]))):
                return settle(votes[0])
            if len(votes) == 2 and votes[0] == votes[1]:
                return settle(votes[0])
            if len(votes) == 3:
                return settle(sum(votes) >= 2)
            a = ballot((*votes, good))
            b = ballot((*votes, not good))
            weighted = a * (1 - p) + b * p
            return max(a, weighted) if mode == "cap" else weighted

        return ballot(())

    return ask(outcomes, (), None)


@pytest.mark.parametrize("p", [0, 100, 10_000, 250_000, 1_000_000])
@pytest.mark.parametrize("outcomes", list(product((False, True), repeat=3)))
@pytest.mark.parametrize(
    "failures", [(False, False, True, True), (False, False, False, False), (True, True, False, True)]
)
def test_direct_ballot_recursion_including_endogenous_lengths(p, outcomes, failures):
    result = bounds(*dataset(outcomes, failures), p)
    reference = [
        expand(Fraction(p, 10**6), outcomes, failures, model, worst)
        for model in ("iid", "cap", "same")
        for worst in (False, True)
    ]
    for i, (expected, value) in enumerate(zip(reference, result, strict=True)):
        slack = UNIT * expected - value if i % 2 == 0 else value - UNIT * expected
        assert 0 <= slack < 20


def test_recent_counts_use_the_settled_reply_and_skip_unasked_steps():
    # The second path reverses the very first report. Only the next three
    # checks should see it as a previous failure, despite the long gaps.
    q = np.zeros((6, 680), bool)
    sites = np.array([8, 30, 100, 301, 640])
    q[:, sites] = True
    good = q.copy()
    kinds, suffix = branch_types(q, good, sites)
    assert kinds == [0] * 5
    assert suffix == [(1, 0, 3), (0, 0, 3), (0, 0, 2), (0, 0, 1), (0, 0, 0)]


def test_target_remains_clean_even_when_first_reply_is_wrong():
    size = 680
    y = np.ones(size, bool)
    plan = np.arange(size) % 8 == 0
    sites = np.flatnonzero(plan)
    batch = np.ones((len(sites) + 1, 3, size), bool)
    batch[:, 1] = plan
    for i, t in enumerate(sites, 1):
        batch[i, 1, t + 1 : t + 17] = True
        if t == 160:
            batch[i, 0, t + 1 : t + 41] = False
            batch[i, 1, t + 1 : t + 57] = True
            batch[i, 2, 50] = False
    cuts = np.array([160, 300, 420, 560])
    v, example = profile(batch, y, y, cuts)
    ref, witness = record(*batch.transpose(1, 0, 2), y, y, cuts, plan)
    assert example == witness
    assert example["time"] == 160 and example["prior"] == [True] * 4
    assert example["observed"] == [False, True, True, True]
    assert example["held"] == [680, 679]
    assert combine([series(*v)] * 20) == cohort([full(*ref)] * 20)
