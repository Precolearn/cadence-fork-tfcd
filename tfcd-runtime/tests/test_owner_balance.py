"""Check one globally mistimed or wrong vote across interleaved anonymous accounts."""

import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_owner_balance as verify
import owner_balance_scores as study


def choices(path):
    return tuple(v[:3] for v in path)


@pytest.mark.parametrize("owners", [(1, 1, 1, 1, 1), (2, 1, 2, 1, 2), (2, 1, 1, 2, 1), (1, 3, 5, 7, 8)])
@pytest.mark.parametrize("style", study.STYLES)
def test_interleaving_recombines_one_wrong_reply_for_the_whole_timeline(style, owners):
    timeline = list(zip([60, 61, 62, 145, 312], owners, strict=True))
    for bits in product((True, False), repeat=len(owners)):
        variants = verify.project(style, list(zip(timeline, bits, strict=True)))
        n, clean = study.simulate(timeline, bits, style)
        assert choices(variants[0]) == tuple(clean)
        serial = Counter()
        for fault in range(n + 1):
            _, plan = study.simulate(timeline, bits, style, fault)
            serial[tuple(plan)] += 1
            if style != "pool":
                assert study.coverage(timeline, bits, plan)[0] == 0
            relabeled = [(t, 111 - p) for t, p in timeline]
            assert study.simulate(relabeled, bits, style, fault)[1] == plan
        assert serial == Counter(map(choices, variants))
        for stop in range(1, len(bits)):
            history = study.simulate(timeline[:stop], bits[:stop], style)[1]
            assert clean[:stop] == history


def test_own_credit_survives_a_gap_but_the_last_borrower_may_be_someone_else():
    timeline = list(enumerate([19, 3, 7, 19], 60))
    truth = [True] * 4
    n, picks = study.simulate(timeline, truth, "owner")
    assert (n, picks) == (6, [(1, 2, 0)] * 3 + [(1, 0, 0)])
    assert study.coverage(timeline, truth, picks) == (0, 1, 1)
    assert study.simulate(timeline, truth, "adjacent")[0] == 8


def test_pool_can_harm_another_receiver_even_when_both_votes_are_right():
    schedule = [(60, 4), (61, 9)]
    truth = [True, False]
    chosen = study.simulate(schedule, truth, "pool")[1]
    assert study.coverage(schedule, truth, chosen) == (-1, 1, 1)
    per_person = study.simulate(schedule, truth, "owner")[1]
    assert per_person == [(1, 2, 0), (0, 1, 0)]


@pytest.mark.parametrize("k", range(41))
def test_all_positive_single_account_attains_the_lower_limit(k):
    assert verify.tariff(k) == study.fee(k)
    tickets, actions = study.simulate([(i, 1) for i in range(k)], [True] * k, "owner")
    assert tickets == study.fee(k) and all(v[0] for v in actions)


@pytest.mark.parametrize(
    "caps", [[], [(1, 2)], [(0, 0), (3, 0), (0, 2)], [(1, 2), (2, 1), (3, 3)], [(2, 2)] * 4]
)
def test_relaxed_prices_match_exhaustive_allocations(caps):
    table = Counter()
    for xs in product(*(range(1 + a + b) for a, b in caps)):
        cost = sum(study.fee(x) + study.fee(max(0, x - b)) for x, (_, b) in zip(xs, caps, strict=True))
        k = sum(xs)
        if k not in table or table[k] > cost:
            table[k] = cost
    for n in range(max(table) + 2):
        for budget in range(0, max(table.values()) + 3, 3):
            exact = dict(
                needed=table.get(n),
                limit=max(table),
                possible=max(i for i, v in table.items() if v <= budget),
            )
            assert study.lower(caps, n, budget) == exact == verify.bounds(caps, n, budget)


@pytest.mark.parametrize("ticks", [[1, 1], [2, 1]])
def test_impossible_receipt_orders_are_rejected(ticks):
    plan = [(t, 0) for t in ticks]
    with pytest.raises(RuntimeError):
        study.simulate(plan, [True, True], "owner")
    with pytest.raises(ValueError):
        verify.project("owner", [(d, True) for d in plan])


def test_no_extra_error_or_unknown_mode():
    with pytest.raises(RuntimeError):
        study.simulate([(0, 0)], [False], "owner", 3)
    with pytest.raises(RuntimeError):
        study.simulate([(0, 0)], [False], "hidden")
    with pytest.raises(ValueError):
        verify.project("invalid", [((0, 0), True)])
    with pytest.raises(RuntimeError):
        study.lower([(2, -1)], 1, 8)
