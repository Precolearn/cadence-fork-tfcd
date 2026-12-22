"""Scalar reference checks and counterexamples to relying on isolated feedback."""

from dataclasses import replace
from itertools import permutations, product

import pytest

from tfcd.door_words import ALL, Lesson, Lexicon
from tfcd.successor import METHODS, Successor, advance, project


def token(i):
    return (203, 30 + i, 11)


def lesson(i, code=None, ok=True):
    return Lesson(token(i), tuple(range(6)), True, (i if code is None else code,), ok)


def link(k, ok):
    return Lesson((*token(0), 77 + k, *token(1)), tuple(range(6)), True, (0, 1), ok)


def ground():
    a = Successor()
    for _ in range(4):
        for i in range(6):
            a = a.observe(lesson(i))
        a = a.observe(link(0, True)).observe(link(1, False))
    assert a.state.worlds == (1 << 2) and not a.near and a.history == (2,)
    return a


def test_normalized_score_update_matches_every_four_hypothesis_step():
    # All possible assignments of three costs, nonempty hard masks and outcomes.
    for costs in product(range(3), repeat=4):
        if min(costs) != 0:
            continue
        best, near = [sum(1 << j for j, v in enumerate(costs) if v == c) for c in (0, 1)]
        for feasible, hits in product(range(1, 16), range(16)):
            score = [
                (c + (0 if hits & (1 << i) else 1)) if feasible & (1 << i) else 100
                for i, c in enumerate(costs)
            ]
            floor = min(score)
            expected = tuple(sum(1 << i for i, v in enumerate(score) if v == floor + k) for k in (0, 1))
            assert advance(best, near, feasible, hits, universe=15) == expected


def test_retained_first_observation_is_replayed_on_syntax_discovery():
    m = Successor()
    first = m.observe(lesson(0))
    assert first.state.initial and first.state.worlds == ALL
    assert first.observe(None) == first and first.observe(lesson(0)) == first
    assert Successor.unpack(first.pack()) == first
    two = first.observe(lesson(1))
    assert two.state == Lexicon().revise(lesson(0)).revise(lesson(1))
    assert not two.history and two.near
    assert two.choose().source == "current"


def test_one_bad_reward_at_large_margin_and_failure_when_repeated():
    stable = ground()
    fault = link(0, False)
    one = stable.observe(fault)
    assert one.state.worlds == stable.state.worlds and one.near
    assert one.orientation((77,)) is None
    assert one.observe(link(0, True)).state == stable.state
    two = one.observe(fault)
    assert two.state.worlds.bit_count() > 1 and two.state.worlds & stable.state.worlds
    three = two.observe(fault)
    assert not three.state.worlds & stable.state.worlds
    assert three.history == stable.history
    # A trustworthy complete survey excludes a missing required object immediately.
    contradicted = stable.observe(Lesson(token(0), (1, 2, 3, 4), True, (1,), False))
    assert not contradicted.state.worlds & stable.state.worlds
    incomplete = stable.observe(Lesson(token(0), (1, 2, 3, 4), False, (1,), False))
    assert incomplete.state.worlds == stable.state.worlds


def test_predicting_a_substitution_is_independent_of_numeric_codes():
    bank = tuple(permutations(range(6)))
    for step in (1, 2, 5):
        later = tuple((x + step) % 6 for x in range(6))
        twice = tuple((x + 2 * step) % 6 for x in range(6))
        for rename in bank:
            index = bank.index(rename)
            successor = bank.index(tuple(rename[x] for x in later))
            expected = bank.index(tuple(rename[x] for x in twice))
            assert project(4 * index + 1, 4 * successor + 2) == 4 * expected + 1


def test_gate_never_prunes_evidence_and_can_decline_an_eligible_prediction():
    base = ground()
    history = (4 * 27 + 2, 4 * 87 + 2, 4 * 94 + 1)
    nxt = project(*history[-2:])
    assert nxt not in history
    mask = (1 << nxt) | (1 << history[0])
    state = replace(base.state, worlds=mask)
    cold = Successor("adaptive", state, 0, history, -1)
    assert cold.choose().withheld and cold.choose().model.worlds == 1 << history[0]
    ready = replace(cold, score=0)
    assert not ready.choose().withheld and ready.choose().model.worlds == 1 << nxt
    assert ready.state == cold.state and ready.observe(lesson(0)).state == cold.observe(lesson(0)).state
    assert replace(cold, method="project").choose() == ready.choose()
    assert replace(ready, method="remember").choose().model.worlds == 1 << history[0]
    assert (
        not replace(ready, state=replace(state, worlds=(1 << history[0]) | (1 << history[1])))
        .choose()
        .model.worlds
        & 1 << nxt
    )


def test_taught_sequence_can_change_the_change_rule_and_bound_memory():
    learner = ground()
    for direction in (1, 2, 3, 4, 5, 0, 1, 2):
        for _ in range(4):
            for x in range(6):
                learner = learner.observe(lesson(x, (x + direction) % 6))
            for j in range(2):
                learner = learner.observe(
                    Lesson(
                        link(j, True).words,
                        tuple(range(6)),
                        True,
                        (direction, (direction + 1) % 6),
                        j == direction % 2,
                    )
                )
        assert learner.state.worlds.bit_count() == 1
        assert learner.history[-1] == learner.state.worlds.bit_length() - 1
        assert len(learner.history) <= 6
        assert Successor.unpack(learner.pack()) == learner
    assert len(learner.history) == 6 and learner.score == 2
    saved = learner.history
    for direction in (4, 2, 1, 3, 0):
        for _ in range(5):
            for x in range(6):
                learner = learner.observe(lesson(x, (x + direction) % 6))
        # Knowing all six names does not resolve either direction.
        assert learner.state.worlds.bit_count() == 4
        assert learner.history == saved and learner.score == 2
        assert learner.orientation((77,)) is None
    scores = []
    for direction in (4, 2, 1, 3, 0):
        for _ in range(5):
            for x in range(6):
                learner = learner.observe(lesson(x, (x + direction) % 6))
            for j in range(2):
                learner = learner.observe(
                    Lesson(
                        link(j, True).words,
                        tuple(range(6)),
                        True,
                        (direction, (direction + 1) % 6),
                        j == direction % 2,
                    )
                )
        scores.append(learner.score)
    assert scores == [1, 0, -1, -2, -2]


def test_serialization_and_corruption():
    trained = ground()
    for method in METHODS:
        m = replace(trained, method=method)
        raw = m.pack()
        assert len(raw) <= 799 and Successor.unpack(raw) == m
        for data in (
            b"",
            raw[:-1],
            raw + b"?",
            b"X" + raw[1:],
            raw[:8] + b"\xff" + raw[9:],
            raw[:9] + b"\x03" + raw[10:],
            raw[:10] + b"\x07" + raw[11:],
        ):
            with pytest.raises(ValueError):
                Successor.unpack(data)
    for kwargs in (
        dict(near=trained.state.worlds),
        dict(history=(2, 2)),
        dict(score=1),
        dict(history=(True,)),
    ):
        with pytest.raises(ValueError):
            replace(trained, **kwargs)
