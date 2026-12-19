"""TCFD 07. The reread gate sees self-disagreement without any correctness signal."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def goal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import goal07

    return goal07


def acquired(goal):
    agent = goal.drift.duel.Participant("raw", 0)
    agent.brain = agent.brain.grow(**goal.life.RECALL)
    agent.cycle([(2, 4, 0), (3, 4, 1)] * 6)
    return SimpleNamespace(brain=agent.brain, lm=None)


def same_state(tmp_path, first, second):
    x = first.save(tmp_path / "actual.npz")
    y = second.save(tmp_path / "expected.npz")
    with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize("view", ["recent", "anchored"])
@pytest.mark.parametrize("memory", [False, True])
def test_fixed_views_exact_06_state(goal, tmp_path, view, memory):
    agent = acquired(goal)
    frozen = goal.goal06.GoalFrozen if memory else goal.drift.Frozen
    original = frozen(copy.deepcopy(agent), view)
    policy = goal.Policy(agent, view, memory=memory)
    assert policy.rank == getattr(original, "rank", None)
    for event in (("owner", 2), ("tool", 3), ("tool", 0), ("owner", 3), ("tool", 2)):
        assert policy.step(*event) == original.step(*event)
        assert policy.frames == original.frames
        assert policy.last_preview is None
    assert policy.reads == (3 if view == "anchored" else 0)
    assert policy.previews == policy.private_sweeps == 0
    same_state(tmp_path, agent.brain, original.agent.brain)


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("reread", [False, True])
def test_auto_only_commits_the_matched_live_path(goal, tmp_path, monkeypatch, memory, reread):
    agent = acquired(goal)
    frozen = goal.goal06.GoalFrozen if memory else goal.drift.Frozen
    control = frozen(copy.deepcopy(agent), "anchored" if reread else "recent")
    policy = goal.Policy(agent, "auto", memory=memory)
    reference = policy.step("owner", 2)
    assert reference == control.step("owner", 2)
    assert policy._stream.command is None
    assert policy.last_preview is None and policy.frames == 2
    simulate = goal.life.simulate
    forced = reference ^ reread
    work_done = []

    def simulate_then_force_disagreement(brain, frames, work):
        assert frames == [goal.life.QUERY]
        # Preview must already have its protected cue when enabled.
        expected = 2 if memory else 3
        np.testing.assert_allclose(brain.history.trace, np.eye(6)[[expected]], atol=1e-8)
        simulate(brain, frames, work)
        work_done.append(work["private_sweeps"])
        return [np.eye(2)[forced]]

    monkeypatch.setattr(goal.life, "simulate", simulate_then_force_disagreement)
    assert policy.step("tool", 3) == control.step("tool", 3)
    assert policy.last_preview == forced
    assert policy.previews == 1 and policy.reads == int(reread)
    assert work_done == [policy.private_sweeps] and work_done[0] > 0
    assert policy.frames == control.frames == 4 + int(reread)
    assert policy.reference == reference
    same_state(tmp_path, agent.brain, control.agent.brain)


def test_lm_queries_do_not_consume_preview_frames_or_correct_the_reference(goal, monkeypatch):
    # Both owner choices deliberately disagree with the environment's scoring rule.
    replies = iter([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    windows = []

    def choose(context):
        windows.append(context)
        return next(replies)

    monkeypatch.delattr(goal.drift, "measure")
    agent = SimpleNamespace(lm=SimpleNamespace(_choose=choose))
    policy = goal.Policy(agent, "auto", memory=False)
    assert policy.step("owner", 2) == 1
    assert policy.step("tool", 3) == 1 and policy.reads == 0
    assert policy.step("tool", 0) == 0 and policy.reads == 1
    assert policy.step("tool", 1) == 0 and policy.reads == 2
    assert policy.reference == 1 and policy.last_preview == 0
    assert policy.step("owner", 3) == 0
    assert policy.reference == 0 and policy.last_preview is None
    assert policy.step("tool", 2) == 0 and policy.reads == 2
    assert policy.frames == 14 and policy.previews == 4 and policy.private_sweeps == 0
    assert policy._stream.command is None and policy.rank is None
    q = goal.life.QUERY
    assert windows == [
        (2, q),
        (2, q, 3, q),
        (2, q, 3, q),
        (3, q, 0, q),
        (q, 0, 2, q),
        (2, q, 1, q),
        (q, 1, 2, q),
        (2, q, 3, q),
        (3, q, 2, q),
        (3, q, 2, q),
    ]


def test_refused_preview_charges_private_work_and_restores_tool_state(goal, monkeypatch):
    agent = acquired(goal)
    policy = goal.Policy(agent, "auto", memory=True)
    policy.step("owner", 2)
    refused = SimpleNamespace(steps=17, qualified=False)
    monkeypatch.setattr(agent.brain, "imagine", lambda rows: (refused,))
    with pytest.raises(RuntimeError, match="private settle refused"):
        policy.step("tool", 3)
    assert policy.previews == 1 and policy.private_sweeps == 17
    assert policy.reads == 0 and policy.frames == 3 and policy.last_preview is None
    np.testing.assert_array_equal(agent.brain.history.trace, np.eye(6)[[3]])


def test_invalid_inputs_do_not_prompt_or_authorize(goal):
    agent = SimpleNamespace(lm=object())
    with pytest.raises(ValueError):
        goal.Policy(agent, "repeat", memory=False)
    with pytest.raises(ValueError):
        goal.Policy(agent, "auto", memory=True)
    policy = goal.Policy(agent, "auto", memory=False)
    for event in (("admin", 2), ("owner", True), ("owner", 0), ("tool", 2)):
        with pytest.raises(ValueError):
            policy.step(*event)
        assert policy.reference is None
        assert policy.frames == policy.previews == policy.reads == 0
