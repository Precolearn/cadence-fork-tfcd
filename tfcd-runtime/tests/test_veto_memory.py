"""Funding permits a choice, but a rejected proposal can still justify asking."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_veto_memory as other
import veto_memory_scores as study


def play(users, labels, policy="veto", error=0):
    schedule = list(enumerate(users, 60))
    method = "all" if policy == "uncapped" else "one"
    return study.simulate(
        schedule, labels, method, error, allow=lambda history: study.permitted(schedule, history, policy)
    )


def points(story, answers):
    return sum((2 * v - 1) * x[0] for v, x in zip(story, answers, strict=True))


@pytest.mark.parametrize("method", study.METHODS)
def test_all_eligible_rechecks_and_faults(method):
    for owners in product([1, 2], repeat=4):
        timeline = list(enumerate(owners, 60))
        for answers in product([0, 1], repeat=4):
            run = list(zip(timeline, answers, strict=True))
            rule = "all" if method == "uncapped" else "one"
            expected = other.paths(
                rule, run, allow=lambda wire, run=run: other.eligible(method, run, wire)
            )
            actual = []
            total, clean = play(owners, answers, method)
            for failure in range(total + 1):
                price, steps = play(owners, answers, method, failure)
                actual.append(tuple(steps))
                assert price == sum(x + y for _, x, y in steps)
                net = {1: 0, 2: 0}
                for owner, truth, step in zip(owners, answers, steps, strict=True):
                    net[owner] += step[0] * (2 * truth - 1)
                    assert sum(net.values()) >= 0
                    if method != "uncapped":
                        assert min(net.values()) >= -1
            assert sorted(actual) == sorted(tuple(q[:3] for q in case) for case in expected)
            assert list(actual[0]) == clean


def test_earlier_rejection_requires_a_ballot_on_a_funded_offer():
    users = [1] * 3
    labels = [0, 1, 0]
    before, old = play(users, labels, "one")
    price, result = play(users, labels)
    assert (before, price) == (3, 4)
    assert old[-1] == (1, 0, 0) and result[-1] == (0, 1, 0)
    assert points(labels, old) == 0 and points(labels, result) == 1
    assert play(users, labels, "clear") == play(users, labels, "one")


def test_rejection_can_also_reduce_future_query_cost():
    answers = [0, 1, 0, 1]
    a, without = play([1] * 4, answers, "one")
    b, with_veto = play([1] * 4, answers)
    assert (a, b) == (6, 5)
    assert points(answers, with_veto) == points(answers, without) + 1


def test_protecting_one_can_expose_someone_else():
    owners = [1, 1, 1, 1, 1, 2]
    labels = [0, 1, 1, 1, 1, 0]
    base, before = play(owners, labels, "one")
    total, after = play(owners, labels)
    assert base == total == 6
    assert points(labels, before) == 4
    assert points(labels, after) == 3
    assert after[-1] == (1, 0, 0)
    assert before[-1] == (0, 1, 0)


def test_wrong_rejection_changes_future_access_only_for_that_recipient():
    assert play([1, 2, 1], [1, 1, 1], error=1)[1] == [(0, 1, 0), (1, 2, 0), (1, 1, 0)]
    assert play([1, 2, 3], [1, 1, 1], error=1)[1][-1] == (1, 0, 0)
    assert play([1, 2, 3], [1, 1, 1], "pool", error=1)[1][-1] == (1, 1, 0)


def test_new_record_starts_without_previous_vetoes():
    play([1, 1, 1], [0, 1, 1])
    assert play([2, 1], [1, 0])[1][-1] == (1, 0, 0)
    assert play([2, 1], [1, 1])[1][-1] == (1, 0, 0)


def test_names_do_not_matter():
    for name in study.METHODS:
        for answers in product([0, 1], repeat=5):
            assert play([1, 2, 2, 1, 1], answers, name) == play([99, 75, 75, 99, 99], answers, name)


def test_memory_lasts_across_positive_vote_and_does_not_read_future():
    outcomes = [(0, 2, 0), (1, 1, 0)]
    for future in [[1], [2, 1, 1]]:
        schedule = list(enumerate([1, 1, *future], 60))
        assert study.permitted(schedule, outcomes, "veto") == (future[0] == 2)
        assert study.permitted(schedule, outcomes, "clear")
        assert not study.permitted(schedule, outcomes, "pool")


def test_reserved_draw_blocks_and_controls():
    ev = study.ROOT / "research/evidence"
    result = json.loads((ev / "veto-memory.json").read_bytes())
    older = json.loads((ev / "personal-limit.json").read_bytes())
    assert result["primary"] == "veto"
    assert len(result["trace"]["trials"]) == 10
    assert len(result["panels"]) == 31
    for tag, cases in result["panels"].items():
        for arm, entry in cases.items():
            rec = entry["methods"]
            if tag in older["panels"]:
                base = older["panels"][tag][arm]["methods"]["one"]
                assert {key: rec["one"][key] for key in base} == base
            else:
                draw = int(tag.split("-")[-1])
                assert draw in [465, 489]
                assert result["trace"]["trials"][tag]["origin"] == draw - 9
            assert rec["one"]["clean"][0] == 0
            assert rec["veto"]["any_floor"] >= -1
            assert rec["veto"]["clean"][0] >= rec["veto"]["clean"][1]
