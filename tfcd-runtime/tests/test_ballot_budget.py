"""Independent event-time checks of ballot costs and the assumptions used to accept a reply."""

import json
import sys
from itertools import combinations, pairwise, product
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ballot_budget_scores as score
import check_ballot_budget as check


def test_two_questions_include_every_local_counterexample():
    record = score.all_rules()
    assert record == check.rules()
    assert {k for k, row in record.items() if not row["false"] and not row["twice"]} == {
        "first",
        "four",
        "five",
    }
    assert record["two"]["false"] > 0 and record["majority"]["false"] > 0
    assert record["drop"]["twice"] > 0
    assert check.direct_triple(6) == 16614


@pytest.mark.parametrize("a,b,c,spent", list(product((0, 1), repeat=4)))
def test_observation_must_be_compatible_with_the_claim(a, b, c, spent):
    actual = score.decode("first", (a, b, c), spent)
    compatible = [t for t in (0, 1) if spent + sum(t != v for v in (a, b, c)) <= 2]
    assert actual == (compatible[0] if len(compatible) == 1 else None)
    assert actual == check.read_triple([a, b, c], spent)


def test_whole_timestamp_and_individual_budgets_differ():
    first = score.decode("first", (0, 1, 0))
    assert first is None
    assert score.decode("first", (1, 1, 0), True) == 1
    assert score.decode("first", (1, 1, 1)) == 1
    # Two different corrupted identities produce indistinguishable answers in two slots.
    assert [(x, y) for x, y in score.SCHEDULE[:2]] == [(0, 1), (2, 3)]
    for truth in product((0, 1), repeat=2):
        voters = [pair[1 - v] for v, pair in zip(truth, score.SCHEDULE[:2], strict=True)]
        answers = [
            tuple(v ^ int(i == bad) for i in pair)
            for v, pair, bad in zip(truth, score.SCHEDULE[:2], voters, strict=True)
        ]
        assert voters[0] != voters[1] and answers == [(0, 1), (0, 1)]


def test_physical_ticks_are_not_query_numbers():
    assert score.best_two([0, 4]) == [0]
    assert score.best_two([0, 5]) == [0, 5]
    # Holding the first reply back by one more step leaves both copies of the
    # first pair outstanding. A first disagreement no longer protects the other.
    queue = [*score.SCHEDULE, score.SCHEDULE[0]]
    assert len(set(queue[:5])) == 5 and len(set(queue[:6])) == 5
    assert len(set(queue[5]) - set(queue[0])) == 0
    three = list(combinations(range(3), 2))
    for stride, valid in ((1, False), (2, True)):
        slots = {i * stride: three[i % 3] for i in range(9)}
        assert all(slots[j] != slots[i] for i, j in combinations(slots, 2) if j - i <= 4) == valid
    assert score.rotation(3, 3) == dict(total=9, feasible=2)
    assert score.rotation(3, 4) == dict(total=27, feasible=0)
    assert score.rotation(4) == dict(total=1296, feasible=120)
    assert score.rotation(4, 6)["feasible"] == 120


@pytest.mark.parametrize("delay", range(1, 10))
def test_best_spacing_matches_every_subsequence(delay):
    times = [0, 1, 3, 4, 7, 10, 10 + delay, 12 + delay, 15 + delay, 21 + delay]
    best = max(
        n
        for n in range(len(times) + 1)
        for pick in combinations(times, n)
        if all(b - a >= 5 for a, b in pairwise(pick))
    )
    assert len(score.best_two(times)) == best
    assert check.dynamic_slots(times) == score.best_two(times)


def branching(start):
    # T=680, only the last 16 steps are needed. An erased reply can both
    # introduce a new question and remove one that was previously asked.
    sites = [start + i for i in (0, 1, 2, 4, 5, 7, 9, 11, 13, 15)]
    sites = [j for j in sites if j < 680]
    masks = np.zeros((len(sites) + 1, 680), bool)
    masks[:, sites] = True
    for i, j in enumerate(sites, 1):
        masks[i, j + 5 : j + 7] ^= True
    return masks


def explicit(asks, spaced):
    # Directly simulate issue, receipt and cost on a short branch. If a split is
    # first resolved after ticketing, earlier two-voter jobs are still outstanding.
    sites = np.flatnonzero(asks[0]).tolist()

    def rollout(faults):
        jobs = {}
        observed = False
        last = -100
        row = 0
        for t in range(sites[0], 680):
            if asks[row, t]:
                width = 3
                if not observed and (spaced or t >= last + 5):
                    width = 2
                    last = t
                jobs[t] = width
            j = t - 4
            if j in faults and j in jobs:
                observed = True
                if jobs[j] == 2:
                    assert not row
                    row = sites.index(j) + 1
        return jobs, int(row != 0)

    nominal, _ = rollout(())
    prices = [sum(nominal.values())]
    lost = 0
    for j in sites:
        later, toss = rollout((j,))
        prices += [sum(later.values())] * nominal[j]
        lost += toss * nominal[j]
        for k in later:
            if k < j + (5 if spaced else 1):
                continue
            changed, toss = rollout((j, k))
            count = nominal[j] * later[k]
            prices += [sum(changed.values())] * count
            lost += toss * count
    return len(prices), lost, max(prices), sum(prices)


@pytest.mark.parametrize("start", range(655, 680))
def test_short_branching_with_inflight_votes_and_cutoff(start):
    asks = branching(start)
    assert score.triple(asks) == check.from_masks(asks)
    assert score.named(asks) == check.identities(asks)
    for spaced in (False, True):
        a = score.mixed(asks, spaced)
        b = check.constrained(asks, spaced)
        assert a == b
        assert tuple(a[k] for k in ("masks", "drop", "peak", "billed")) == explicit(asks, spaced)


def test_reject_early_change():
    asks = branching(660)
    asks[1, 663] = True
    with pytest.raises(RuntimeError, match="observation"):
        score.triple(asks)
    with pytest.raises(ValueError, match="early"):
        check.identities(asks)


def test_evidence():
    saved = json.loads((score.ROOT / "research/evidence/ballot-budget.json").read_bytes())
    assert saved["protocol"] == score.PLAN and saved["parent"] == score.PARENT
    assert len(saved["panels"]) == 80
    assert sum(row["first"]["masks"] for row in saved["panels"]) == 19952078
    for row in saved["panels"]:
        a = row["first"]
        q = row["checked"]["cases"] - 1
        assert row["checked"]["least"] == row["checked"]["baseline"]
        assert a["masks"] == 1 + 3 * q + 3 * q + a["different"]
        assert a["masks"] - a["drop"] >= 1
        assert a["tail"] == 3 and a["clean"] == 3 * q and comb(3, 2) * q == a["both"]
        assert row["named"]["clean"] == row["spaced"]["clean"] < row["mixed"]["clean"] < a["clean"]
