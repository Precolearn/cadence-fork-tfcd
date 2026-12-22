"""Closed-loop actions are checked against replies, not just against intended routes."""

from pathlib import Path

import pytest

from tfcd.play import Attempt, Goal, Map
from tfcd.play_space import INSTRUMENTS, Device


def learn(kind, seed=47):
    toy = Device.create(kind, seed)
    mental = Map(toy.sense())
    for _ in range(4):
        if mental.known == 32:
            break
        visits = mental.seek(toy.press, 16)
        assert len(visits) > 0 and not any(s.miss for s in visits)
    assert mental.known == 32 and mental.here == toy.sense()
    return toy, mental


def test_unobserved_edges_cannot_be_assumed_safe_or_impossible():
    device = Device.create("lights", 22)
    graph = Map(device.sense())
    x = graph.here
    assert graph.attempt(Goal(("ABA",), x), device.press).decision == "impossible"
    plan = Goal(("ABCACA",))
    assert graph.attempt(Goal(("ABA",), (x + 1) % 8), device.press).decision == "unknown"
    assert graph.pressed == 0
    one = graph.attempt(plan, device.press, limit=4)
    assert one.decision == "unknown" and len(one.steps) == graph.known == 4
    for _ in range(3):
        trial = graph.attempt(plan, device.press)
    assert trial.decision == "impossible" and graph.known == 32
    assert Attempt.read(trial.pack()) == trial


@pytest.mark.parametrize("kind", INSTRUMENTS)
def test_compound_intent_budget_and_counterexample(kind):
    toy, graph = learn(kind)
    seq = Goal(("ABA", "ABAB"))
    before = toy.pack()
    plan = graph.route(seq)
    assert plan and seq.covers(plan.states[-1 - seq.cost :])
    short = graph.attempt(seq, toy.press, limit=seq.cost - 1)
    assert short.decision == "budget" and not short.steps and toy.pack() == before
    trial = graph.attempt(seq, toy.press)
    assert trial.decision == "done" and trial.seen == plan.states
    assert Map.read(graph.pack()).pack() == graph.pack()
    assert Device.read(toy.pack()).pack() == toy.pack()
    # Only the display is returned. The controller is not told which edge changes.
    seen = []

    def wrong(k):
        seen.append(k)
        return (toy.press(k) + 1) % 8

    bad = graph.attempt(seq, wrong)
    assert len(seen) == len(bad.steps) == graph.known == graph.revisions == 1
    assert bad.decision == "changed" and bad.steps[-1].miss
    assert bad.seen[-1] == graph.here and graph.frontier()
    extra = bad.pack()
    extra[3].append([0, None, 0])
    with pytest.raises(ValueError):
        Attempt.read(extra)


def test_enumeration_checks_endpoints_when_one_word_follows_another(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import play_oracle as ref

    oracle = ref.Enumeration("tank")
    for start in range(8):
        graph = Map(start, oracle.table.copy(), 32)
        for q in (("ABCA", "ABAB"), ("ABACA", "ABCDCD"), ("ABCDEFG",), ("ABABAC",)):
            for v in (0, 1, 7, None):
                goal = Goal(q, v)
                assert graph.route(goal) == oracle.lookup(start, goal)


def test_context_and_map_integrity():
    for words in (("BCB",), ("AA",), ("ABB",), ("ABCA", "ABC", "ABC")):
        with pytest.raises(ValueError):
            Goal(words)
    with pytest.raises(ValueError):
        Goal(("ABC",), False)
    device, graph = learn("lights")
    doc = graph.pack()
    doc[1][1] = False
    with pytest.raises(ValueError):
        Map.read(doc)
    before = graph.pack()
    for invalid in (True, -1, 5):
        with pytest.raises(ValueError):
            graph.act(invalid, device.press)
    assert graph.pack() == before
    stamp = device.pack()
    stamp[2] = [1] * 4
    with pytest.raises(ValueError):
        Device.read(stamp)
