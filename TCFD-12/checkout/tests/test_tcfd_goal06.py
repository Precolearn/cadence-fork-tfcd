"""TCFD 06 protected history projection, external exposure and ablation."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def goal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import goal06

    return goal06


def acquired(goal, decay=0.0):
    duel = goal.drift.duel
    agent = duel.Participant("raw", 0)
    agent.brain = agent.brain.grow(**duel.life.RECALL, history_decays=(decay,))
    agent.cycle([(2, 4, 0), (3, 4, 1)] * 6)
    # Give the policy no episode records, teacher, reward or execution API.
    return SimpleNamespace(brain=agent.brain, lm=None)


EVENTS = (("owner", 2), ("tool", 3), ("tool", 0), ("tool", 1), ("owner", 3), ("tool", 2))


@pytest.mark.parametrize("view", ["recent", "anchored"])
def test_only_owner_replaces_slot_and_only_query_chooses(goal, view, monkeypatch):
    agent = acquired(goal)
    policy = goal.GoalFrozen(agent, view)
    brain = agent.brain
    graph = brain.connectome
    weights = brain.brain.weights.copy()
    ports = graph.populations
    edges = dict(zip(zip(graph.pre, graph.post, strict=True), weights, strict=True))
    projection = np.array([[edges[h, a] for a in ports["association"]] for h in ports["history"]])
    assert 0 < policy.rank < len(projection)
    assert policy.slot is None
    act = brain.act
    seen = []

    def observe(rows, *, greedy):
        assert greedy
        trace = brain.history.trace.copy()
        action = act(rows, greedy=greedy)
        seen.append((int(rows.argmax()), trace, int(action[0])))
        return action

    monkeypatch.setattr(brain, "act", observe)
    monkeypatch.delattr(goal.drift, "measure")
    count = 0
    for origin, token in EVENTS:
        seen.clear()
        previous = policy.slot
        choice = policy.step(origin, token)
        if origin == "owner":
            owner = token
            assert policy.slot is not previous
            assert not np.array_equal(policy.slot, previous)
        else:
            assert policy.slot is previous
        assert not policy.slot.flags.writeable
        assert not np.shares_memory(policy.slot, brain.history.trace)
        np.testing.assert_allclose(policy.slot, projection[[owner]])
        assert policy.command == (owner if view == "anchored" else None)
        assert policy.window == ()
        anchor = [owner] if view == "anchored" and origin == "tool" else []
        expected = [token, *anchor, goal.drift.duel.life.QUERY]
        assert [s[0] for s in seen] == expected
        count += len(expected)
        assert policy.frames == count
        # The distractor was acted on. Its native one-step trace was replaced
        # for the query, which actually advanced the history again.
        np.testing.assert_allclose(seen[-1][1], np.eye(6)[[owner]], atol=1e-8)
        np.testing.assert_array_equal(brain.history.trace, np.eye(6)[[expected[-1]]])
        assert choice == seen[-1][2]
    np.testing.assert_array_equal(weights, brain.brain.weights)


def test_captures_processed_trace_even_when_decayed(goal):
    agent = acquired(goal, decay=0.25)
    policy = goal.GoalFrozen(agent, "recent")
    policy.step("owner", 2)
    assert np.linalg.norm(policy.slot) > 0
    np.testing.assert_allclose(policy.slot, 0.75 * policy._project[[2]])


def test_no_learned_edges_no_cue_information(goal):
    duel = goal.drift.duel
    agent = duel.Participant("raw", 1)
    with pytest.raises(ValueError, match="heard history"):
        goal.GoalFrozen(agent, "recent")
    agent.brain = agent.brain.grow(**duel.life.RECALL)
    with np.errstate(all="raise"):
        policy = goal.GoalFrozen(agent, "recent")
    assert policy.rank == 0
    for event in EVENTS:
        policy.step(*event)
        assert not policy.slot.any()


@pytest.mark.parametrize("view", ["recent", "anchored"])
def test_disabled_matches_frozen_including_saved_state(goal, view, tmp_path):
    agent = acquired(goal)
    base = goal.drift.Frozen(copy.deepcopy(agent), view)
    disabled = goal.GoalFrozen(agent, view, enabled=False)
    for event in EVENTS:
        assert disabled.step(*event) == base.step(*event)
        assert disabled.frames == base.frames
        assert disabled.slot is None
    actual = agent.brain.save(tmp_path / "disabled.npz")
    expected = base.agent.brain.save(tmp_path / "frozen.npz")
    with np.load(actual, allow_pickle=False) as a, np.load(expected, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_invalid_events_cannot_authorize_or_advance(goal):
    agent = acquired(goal)
    with pytest.raises(ValueError):
        goal.GoalFrozen(agent, "repeat")
    policy = goal.GoalFrozen(agent, "recent")
    for event in (("tool", 2), ("owner", 0), ("owner", True), ("owner", 4), ("admin", 3)):
        with pytest.raises(ValueError):
            policy.step(*event)
        assert policy.frames == 0 and policy.slot is None
