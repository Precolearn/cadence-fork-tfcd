"""Causal pressure, continuous probes and branch accounting for TCFD 06."""

from pathlib import Path

import numpy as np
import pytest

import cadence as cd


@pytest.fixture
def adaptive(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import adaptive

    return adaptive


def confirmed(module, labels=(0, 1, 0, 1)):
    evidence = [module.selective.Evidence() for _ in labels]
    for state, choice in zip(evidence, labels, strict=True):
        state.observe(choice, 1)
        state.observe(choice, 1)
    return evidence


def test_pressure_uses_eight_paid_decisions_and_hysteresis(adaptive):
    gate, inputs = adaptive.Pressure(), confirmed(adaptive)
    assert gate.threshold == 2 and gate.inspect(inputs) == "below_threshold"
    assert not gate.observe(-1)
    assert gate.inspect(inputs) == "below_threshold"
    assert not gate.observe(-1)
    assert gate.inspect(inputs) is None
    assert gate.observe(-1)
    assert gate.locked and gate.threshold == 6
    for _ in range(3):
        assert gate.inspect(inputs) == "below_threshold"
        assert not gate.observe(-1)
    assert gate.inspect(inputs) is None
    gate.caution = 8
    assert gate.threshold == 8 and gate.inspect(inputs) == "below_threshold"
    for reward in (None, 0, None, 0):
        assert not gate.observe(reward)
    assert gate.caution == 8 and len(gate.errors) == 6
    gate.observe(-1)
    gate.observe(-1)
    assert gate.inspect(inputs) is None
    gate.observe(1)
    assert gate.locked and sum(gate.errors) == 7 and gate.inspect(inputs) == "below_threshold"
    gate.observe(1)
    assert not gate.locked and gate.caution == 4 and gate.threshold == 4
    assert gate.inspect(inputs) is None
    for _ in range(4):
        gate.observe(1)
    assert list(gate.errors) == [True] * 2 + [False] * 6
    assert gate.caution == 0 and gate.threshold == 2 and gate.inspect(inputs) is None
    gate.observe(1)
    assert gate.inspect(inputs) == "below_threshold"
    assert gate.inspect(confirmed(adaptive, (1, 1, 0, 1))) == "conflicting_cues"
    inputs[-1].observe(0, 1)
    assert gate.inspect(inputs) == "incomplete_evidence"


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ([0, 1, 1, 1, 1], [1, 1, 1, 1, 1], "commit"),
        ([1, 0, 1, 1, 1], [1, 1, 1, 1, 1], "commit"),
        ([0, 0, 1, 1, 1], [0, 1, 1, 1, 1], "action_wrong"),
        ([0, 0, 1, 1, 1], [1, 0, 1, 1, 1], "target_wrong"),
        ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1], "already_correct"),
        ([0, 0, 1, 1, 1], [1, 1, 0, 1, 1], "opposite_lost"),
        ([0, 0, 0, 1, 0], [1, 1, 1, 0, 1], "old_lost"),
        ([0, 0, 0, 0, 1], [1, 1, 1, 1, 0], "old_lost"),
    ],
)
def test_verdict_preserves_each_control_and_checks_sampled_action(adaptive, before, after, reason):
    assert adaptive.verdict(before, after) == reason
    assert adaptive.hits([0, 1, 0, 0, 1], [1, 0, 0, 1]) == [False, True, True, True, True]


@pytest.mark.parametrize("rollback", [False, True])
def test_consecutive_probes_keep_the_whole_pending_winner(
    adaptive, rollback, monkeypatch, tmp_path
):
    agent = adaptive.Adaptive(0)
    agent.brain = agent.brain.grow(**adaptive.life.RECALL)
    agent.cycle([(None, 0, 0), (None, 1, 1)] * 2 + [(2, 4, 0), (3, 4, 1)] * 2)
    if rollback:
        # Exercise the alternative state transfer on exactly the same two paid branches.
        monkeypatch.setattr(adaptive, "verdict", lambda *_: "old_lost")
    simulate, execute = adaptive.life.simulate, agent.execute
    pending = []

    def observe(brain, frames, work):
        if len(frames) > 1:
            assert tuple(frames) == (3, 4, 2, 4, 0, 1)
            assert brain.pending_feedback
            pending.append(brain.save(tmp_path / f"fork-{len(pending)}.npz"))
        return simulate(brain, frames, work)

    def check(action, target):
        if pending:
            assert len(pending) == 2 and agent.brain.pending_feedback
            selected = pending[0 if rollback else 1]
            actual = agent.brain.save(tmp_path / "live.npz")
            with (
                np.load(selected, allow_pickle=False) as a,
                np.load(actual, allow_pickle=False) as b,
            ):
                assert set(a.files) == set(b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            assert action == agent.events[-1]["normal" if rollback else "repaired"][0]
        return execute(action, target)

    monkeypatch.setattr(adaptive.life, "simulate", observe)
    monkeypatch.setattr(agent, "execute", check)
    steps = []
    with cd.record_settlements(lambda r: steps.append(r.steps)):
        row = agent.cycle([(2, 4, 1), (3, 4, 0)] * 6)
    assert len(pending) == 2 and not agent.brain.pending_feedback
    assert [e["step"] for e in row["events"]] == list(range(6, 14))
    event = row["events"][-1]
    assert event["errors"] == 3 and event["limit"] == 2
    assert event["verdict"] == ("old_lost" if rollback else "commit")
    assert agent.monitor.caution == (7 if rollback else 0)
    work = row["work"]
    assert work["checks"] == 10 and work["discarded_updates"] == 1
    assert work["commits" if not rollback else "rollbacks"] == 1
    assert work["private_sweeps"] > work["discarded_sweeps"] > 0
    assert work["discarded_lessons"] == int(rollback)
    assert work.get("lessons", 0) == int(not rollback)
    assert work["graph_sweep_edges"] == sum(steps) * row["before"]["synapses"]
    assert work["outcomes"] == work["executions"] == 13 and work["proposals"] == 14


def synthetic_row(adaptive, monkeypatch):
    # The third episode flips both cues. Two errors before step 6 enable
    # speculation. Losing the old 0 raises the threshold on the very next choice.
    batches = [
        ("direct", [(None, 0, 0), (None, 1, 1)] * 2),
        ("context", [(2, 4, 0), (3, 4, 1)] * 2),
        ("reversal", [(2, 4, 1), (3, 4, 0)] * 3),
    ]
    monkeypatch.setattr(adaptive.duel, "stream", lambda *_: iter(batches))
    events = [
        dict(
            step=6,
            cue=2,
            observed=1,
            predicted=0,
            proposed=True,
            errors=2,
            limit=2,
            locked=False,
            caution=0,
            labels=[1, 0, 0, 1],
            normal=[0, 1, 0, 0, 1],
            repaired=[1, 1, 0, 1, 1],
            verdict="old_lost",
            changed_edges=8,
            accepted=True,
            qualified=False,
        ),
        dict(
            step=7,
            cue=3,
            observed=0,
            predicted=1,
            proposed=True,
            errors=3,
            limit=4,
            locked=False,
            caution=7,
            verdict="below_threshold",
        ),
    ]
    episodes = []
    for index, actions in enumerate(("0101", "0101", "000000")):
        n = len(actions) + 1 + int(index != 0)
        private = (0, 1, 10)[index]
        synapses = 704 if index == 2 else 416
        work = dict(
            proposals=n,
            aroused=n,
            sweeps=n,
            aroused_sweeps=n,
            private_sweeps=private,
            graph_sweep_edges=(n + private) * synapses,
        )
        if index == 2:
            work.update(
                reviews=2,
                changes=2,
                proposals_guarded=2,
                vetoes=1,
                rollbacks=1,
                discarded_lessons=1,
                discarded_sweeps=4,
                checks=10,
            )
        episodes.append(
            dict(
                before=dict(history=index == 2, synapses=synapses),
                decision=dict(grow=True) if index == 1 else None,
                work=work,
                actions=actions,
                events=events if index == 2 else [],
                alarm_steps=[],
            )
        )
    return dict(seed=0, episodes=episodes)


@pytest.mark.parametrize(
    ("where", "field", "value"),
    [
        (0, "step", 5),
        (0, "errors", 3),
        (0, "locked", True),
        (0, "labels", [1, 1, 0, 1]),
        (0, "normal", [1, 1, 0, 0, 1]),
        (0, "repaired", [True, 1, 0, 1, 1]),
        (0, "verdict", "commit"),
        (1, "caution", 8),
        (1, "limit", 2),
        (1, "changed_edges", 1),
        ("work", "checks", 8),
        ("work", "discarded_lessons", 0),
        ("work", "graph_sweep_edges", 1),
        ("episode", "alarm_steps", [5]),
    ],
)
def test_audit_rejects_tampering(adaptive, monkeypatch, where, field, value):
    row = synthetic_row(adaptive, monkeypatch)
    adaptive.audit(row)
    ep = row["episodes"][-1]
    target = ep if where == "episode" else ep["work"] if where == "work" else ep["events"][where]
    target[field] = value
    with pytest.raises(ValueError):
        adaptive.audit(row)
