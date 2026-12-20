"""Outcome ownership, private review and bounded local teaching in TCFD."""

import copy
from pathlib import Path

import numpy as np
import pytest

import cadence as cd

# The first two outcomes establish a mapping. Each new mapping is witnessed twice
# before the immediately following query can trigger a review.
SWITCHES = [(2, 4, 0)] * 2 + [(2, 4, 1)] * 8 + [(2, 4, 0)] * 8


@pytest.fixture
def selective(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import selective

    return selective


def grown(module, repair=True):
    agent = module.Selective(0, repair=repair)
    agent.brain = agent.brain.grow(**module.life.RECALL)
    return agent


def test_only_two_consecutive_resolved_contradictions_enable_review(selective):
    state = selective.Evidence()
    for action, reward in [(0, 0), (2, 1), (0, -2)]:
        with pytest.raises(ValueError):
            state.observe(action, reward)
    assert state.count == 0 and state.label is None
    assert not state.observe(0, -1)
    assert state.label is None
    assert not state.observe(1, 1)
    assert state.label == 1 and state.remaining == 0
    for choice, reward in [(0, 1), (1, 1), (1, -1)]:
        assert not state.observe(choice, reward)
        assert state.label == 1 and state.remaining == 0
    assert state.observe(0, 1)
    assert state.label == 0 and state.remaining == selective.REVIEW_LIMIT
    state.remaining -= 1
    assert not state.observe(1, -1)
    assert state.remaining == selective.REVIEW_LIMIT - 1


def test_delayed_reward_belongs_to_preceding_cue_even_across_wait(selective):
    agent = grown(selective)
    q = selective.life.QUERY
    agent.execute(agent.issue(2), None)
    agent.execute(agent.issue(q), 1)
    owner = agent.brain.decision_id
    agent.sense(3)
    assert agent.brain.decision_id == owner
    assert agent.evidence[2].count == agent.evidence[3].count == 0
    agent.execute(agent.issue(q), 0)
    assert agent.evidence[2].candidate == 1 and agent.evidence[3].count == 0
    agent.issue(selective.life.END, terminal=True)
    assert agent.evidence[3].candidate == 0 and agent.previous is None
    assert agent.work["outcomes"] == agent.work["executions"] == 3
    assert agent.work["reviews"] == 0


def test_readonly_matches_raw_actions_and_complete_checkpoint(selective, tmp_path):
    reader = grown(selective, repair=False)
    control = selective.duel.Participant("raw", 0)
    control.brain = control.brain.grow(**selective.life.RECALL)
    observed, baseline = reader.cycle(SWITCHES), control.cycle(SWITCHES)
    assert observed["actions"] == baseline["actions"]
    assert [e["step"] for e in observed["events"]] == [6, 7, 8, 9, 14, 15, 16, 17]
    assert all(not e["proposed"] for e in observed["events"])
    work = observed["work"]
    assert work["changes"] == 2 and work["reviews"] == 2 * selective.REVIEW_LIMIT
    assert work["private_sweeps"] > 0 and not work.get("lessons")
    extra = work["graph_sweep_edges"] - baseline["work"]["graph_sweep_edges"]
    assert extra == work["private_sweeps"] * observed["before"]["synapses"]
    a = reader.brain.save(tmp_path / "reader.npz")
    b = control.brain.save(tmp_path / "raw.npz")
    with np.load(a, allow_pickle=False) as first, np.load(b, allow_pickle=False) as second:
        assert set(first.files) == set(second.files)
        for key in first.files:
            np.testing.assert_array_equal(first[key], second[key], err_msg=key)


def test_real_corrections_stay_on_one_history_row_and_all_work_is_counted(selective, monkeypatch):
    agent = grown(selective)
    b = agent.brain
    c = b.connectome
    allowed = (c.pre == c.populations["history"][2]) & np.isin(c.post, c.populations["association"])
    np.testing.assert_array_equal(selective.local_mask(b, 2), allowed)
    original_live = b.live
    changed = []
    lesson_effect = []

    def observe(row, **kwargs):
        if kwargs.get("lesson") is None:
            return original_live(row, **kwargs)
        assert kwargs["decision_id"] == b.decision_id
        before = b.brain.efficacy.copy()
        bias = b.brain.bias.copy()
        # The same masks also apply to the preceding reward. Isolate the lesson
        # with a matched copy, keeping its diagnostic work outside the live run.
        control = copy.deepcopy(b)
        with cd.record_settlements(lambda _: None):
            cd.Brain.live(control, row, **{k: v for k, v in kwargs.items() if k != "lesson"})
        action = original_live(row, **kwargs)
        moved = b.brain.efficacy != before
        assert not moved[~allowed].any()
        np.testing.assert_array_equal(b.brain.bias, bias)
        lesson_effect.append(np.any(b.brain.efficacy[allowed] != control.brain.efficacy[allowed]))
        changed.append(int(moved.sum()))
        return action

    monkeypatch.setattr(b, "live", observe)
    steps = []
    with cd.record_settlements(lambda record: steps.append(record.steps)):
        result = agent.cycle(SWITCHES)
    work = result["work"]
    assert work == agent.work
    assert work["graph_sweep_edges"] == sum(steps) * c.synapses
    assert work["outcomes"] == work["executions"] == len(SWITCHES) + 1
    assert work["proposals"] == work["outcomes"] + 1
    assert not b.pending_feedback and agent.pending is None
    assert work["lesson_sweeps"] > 0 and work["edges_written"] == sum(changed) > 0
    assert any(lesson_effect)
    for event in result["events"]:
        assert event["proposed"] == (event["predicted"] != event["observed"])
    corrections = [e for e in result["events"] if e["proposed"]]
    assert [e["changed_edges"] for e in corrections] == changed
    assert work["lessons"] == len(changed)
    assert work["accepted"] == sum(e["accepted"] for e in corrections)
    assert work["qualified_lessons"] == sum(e["qualified"] for e in corrections)


@pytest.mark.parametrize("custom_rate", [False, True])
def test_failed_live_restores_prior_masks_and_rate(selective, monkeypatch, custom_rate):
    agent = grown(selective)
    learner = agent.brain.learner
    mask = selective.local_mask(agent.brain, 2)
    learner.plastic_synapses[np.flatnonzero(mask)[0]] = False
    learner.plastic_neurons[::3] = False
    synapses, neurons = learner.plastic_synapses.copy(), learner.plastic_neurons.copy()
    rate = np.linspace(0.1, 1.0, len(mask)) if custom_rate else None
    learner.synapse_rate = rate

    def fail(*args, **kwargs):
        np.testing.assert_array_equal(learner.plastic_synapses, mask & synapses)
        assert not learner.plastic_neurons.any()
        expected = (rate if custom_rate else np.ones(len(mask))) * selective.GAIN
        np.testing.assert_array_equal(learner.synapse_rate, expected)
        raise RuntimeError("injected refusal")

    monkeypatch.setattr(agent.brain, "live", fail)
    with pytest.raises(RuntimeError, match="injected refusal"):
        agent._correct(2, 1, -1.0, 1)
    assert learner.synapse_rate is rate
    np.testing.assert_array_equal(learner.plastic_synapses, synapses)
    np.testing.assert_array_equal(learner.plastic_neurons, neurons)
