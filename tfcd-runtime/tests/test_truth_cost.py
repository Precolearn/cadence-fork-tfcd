"""Separate approval, counterexamples, and true-positive audit probabilities."""

import json
import sys
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_truth_cost as verify
import truth_cost_scores as score


@pytest.mark.parametrize("q", [1, 2, 3, 4, 7])
def test_error_extremes_with_and_without_truth(q):
    cases = list(product(((0, 1, 0), (0, 0, 0)), repeat=q))
    for sequence in cases:
        for value in (-1, 0, 1):
            rows = [(*p, value) for p in sequence]
            assert score.bounds(rows, 3) == verify.complete(rows, 3)


def test_over_budget_but_truthful_acceptance():
    unknown = -1
    legal = ((0, 1, 1, unknown),)
    assert score.bounds(legal, 3)[4:] == (1, 0, 0, 1)
    first_wrong = ((0, 1, 1, 0), (0, 1, 1, 1))
    assert score.bounds(first_wrong, 3)[4:] == (2, 0, 0, 1)
    later_wrong = tuple(reversed(first_wrong))
    assert score.bounds(later_wrong, 3)[4:] == (2, 1, 1, 2)
    assert score.bounds(((1, 1, 1, unknown),), 3) == (9, 0, 3, 0, 0, 0, 1, 0)
    assert score.bounds(((1, 1, 1, 0),), 3) == (8, 3, 3, 0, 2, 1, 1, 2)


def test_unanswered_pairs_and_partial_knowledge():
    # The two singleton truths matter even when an inspected pair is known.
    assert score.bounds(((-1, -1, 1),), 2)[1:4] == (0, 0, 2)
    assert score.bounds(((-1, 0, -1),), 2)[1:5] == (0, 1, 1, 1)
    assert score.bounds(((1, 0, -1), (1, -1, -1)), 2)[1:5] == (1, 2, 1, 0)
    for row in product((-1, 0, 1), repeat=3):
        for second in product((-1, 0, 1), repeat=3):
            assert score.bounds((row, second), 2) == verify.complete((row, second), 2)


@pytest.mark.parametrize("bad", [(1, 0, 1, 2), (1, 0, 1), (1, 0, 1, 0, 0), (1, 0, -2, 0)])
def test_bad_ledgers_rejected(bad):
    with pytest.raises(RuntimeError):
        score.bounds([bad], 3)


@pytest.mark.parametrize("q", range(1, 10))
def test_only_these_sites_need_truth(q):
    for s in range(q + 1):
        sites = score.relevant(q, s)
        assert sites == len(verify.audit_sites([2] * s + [0] * (q - s)) or [])
        if s >= 3:
            assert score.one_file(q, s)["already_over"] and sites == 0
            continue
        for m in range(sites + 1):
            # A single abnormal position is the hardest file. In a uniform
            # sample, check each possible position rather than average over it.
            if not sites:
                continue
            selected = list(combinations(range(sites), m))
            for j in range(sites):
                missed = sum(j not in group for group in selected)
                assert missed * sites == len(selected) * (sites - m)


@pytest.mark.parametrize("q", range(1, 11))
def test_before_and_after_revealing_votes(q):
    for m in range(q + 1):
        for before in (False, True):
            direct = verify.revealed_value(q, m, before)
            assert Fraction(*score.reveal(q, m, before)) == direct
            assert direct == (int(m < q) if before else verify.draws(q, m))


@pytest.mark.parametrize("n,k", list(product(range(1, 5), range(1, 5))))
def test_file_search_against_all_choices(n, k):
    for b in range(1, n + 1):
        for cap in range(n * k + 1):
            count = score.successes(n, k, b, cap)
            assert verify.extrema((k,) * n, b, cap) == (count, count)
            assert count <= comb(n, b) * k**b
        goal = score.all_found(n, k, b)
        assert Fraction(*goal["below"]) < Fraction(19, 20) <= Fraction(*goal["at"])
        assert score.catch_one(n, k, b) == verify.first_witness(n, k, b)


def test_quota_transfer_and_unequal_counterexamples():
    assert score.static_hits(2, 2, 3) == 2 and score.successes(2, 2, 2, 3) == 3

    # One bad file, lengths 1 and 3. Uniform file order checks the short
    # file only 1/2 of the time. Leave it last with probability 1/4 instead.
    def success(last):
        lengths = (1, 3)
        result = []
        for bad in (0, 1):
            found = 0
            for order, p in [((1, 0), last), ((0, 1), 1 - last)]:
                start = 0 if bad == order[0] else lengths[order[0]]
                found += p * sum(start + j <= 3 for j in range(1, lengths[bad] + 1)) / lengths[bad]
            result.append(found)
        return min(result)

    assert success(Fraction(1, 2)) == Fraction(1, 2)
    assert success(Fraction(1, 4)) == Fraction(3, 4)
    assert verify.extrema((1, 3), 1, 3) == (3, 3)


def test_thresholds():
    report = json.loads((score.ROOT / "research/evidence/truth-cost.json").read_bytes())
    assert report["protocol"] == score.PLAN and report["parent"] == score.PARENT
    assert report["batch"]["limit"] == 18251 and report["batch"]["hardest"] == [3]
    assert report["batch"]["found"][-1]["minimum"] == 10438
    assert report["batch"]["static"] == 18788
    assert report["three"]["paths"] == 346200 and report["two"]["paths"] == 20439
    assert sum(x["arrived"] for x in report["measured"]) == 18743
    assert report["after"] == [2519, 27495] and report["sealed"] == [11, 235]
