"""TCFD 05 branch isolation, charged speculation and witnessed controls."""

from pathlib import Path

import numpy as np
import pytest

import cadence as cd

# Observe both old choices and both contextual choices twice, including the
# final reward at the end frame. The next episode reverses just one mapping.
ACQUIRE = [(None, 0, 0), (None, 1, 1)] * 2 + [(2, 4, 0), (3, 4, 1)] * 2
CHANGE = [(2, 4, 1)] * 7


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import guarded

    return guarded


def prepare(module, agent):
    agent.brain = agent.brain.grow(**module.life.RECALL)
    agent.cycle(ACQUIRE)
    assert [agent.evidence[k].label for k in (2, 3)] == [0, 1]
    if isinstance(agent, module.Guarded):
        assert [agent.direct[k].label for k in (0, 1)] == [0, 1]
        assert all(e.count == 2 for e in (*agent.direct.values(), *agent.evidence.values()))
    return agent


def same_checkpoint(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize("commit", [True, False])
def test_forced_branch_matches_whole_live_state_and_charges_both_paths(
    guarded, monkeypatch, tmp_path, commit
):
    agent = prepare(guarded, guarded.Guarded(7))
    reference = prepare(guarded, guarded.selective.Selective(7, repair=commit))
    decision = "commit" if commit else "target_wrong"
    monkeypatch.setattr(guarded, "verdict", lambda before, after: decision)

    def follow(subject, name):
        execute = subject.execute

        def checkpoint(action, target):
            # Pending choice immediately after the first review, before execution.
            if subject.work["proposals"] == 4:
                assert subject.brain.pending_feedback
                subject.brain.save(tmp_path / f"{name}-pending.npz")
            return execute(action, target)

        monkeypatch.setattr(subject, "execute", checkpoint)
        steps = []
        with cd.record_settlements(lambda record: steps.append(record.steps)):
            result = subject.cycle(CHANGE)
        work = result["work"]
        assert work["graph_sweep_edges"] == sum(steps) * result["before"]["synapses"]
        assert work["outcomes"] == work["executions"] == len(CHANGE) + 1
        assert work["proposals"] == work["outcomes"] + 1
        assert subject.pending is None and not subject.brain.pending_feedback
        return result

    live, expected = follow(agent, "live"), follow(reference, "ref")
    assert live["actions"] == expected["actions"]
    same_checkpoint(tmp_path / "live-pending.npz", tmp_path / "ref-pending.npz")
    same_checkpoint(
        agent.brain.save(tmp_path / "live.npz"), reference.brain.save(tmp_path / "ref.npz")
    )

    event = live["events"][0]
    assert event["step"] == 4 and event["verdict"] == decision
    assert event["probes"] == (2, 3, 0, 1) and event["labels"] == (1, 1, 0, 1)
    assert event["changed_edges"] > 0
    work = live["work"]
    assert work == agent.work
    forks = work["commits" if commit else "rollbacks"]
    assert forks > 0 and work["checks"] == 8 * forks
    assert work.get("lessons", 0) == (forks if commit else 0)
    assert work["discarded_lessons"] == (0 if commit else forks)
    assert work["discarded_updates"] == forks
    extra = work["private_sweeps"] - expected["work"]["private_sweeps"]
    assert extra > work["discarded_sweeps"] > 0


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ([0, 1, 0, 1], [1, 1, 0, 1], "commit"),
        ([0, 1, 1, 1], [0, 1, 1, 1], "target_wrong"),
        ([1, 1, 1, 1], [1, 1, 1, 1], "already_correct"),
        ([0, 1, 1, 1], [1, 0, 1, 1], "opposite_lost"),
        # An improvement on one old cue cannot buy an error on the other.
        ([0, 1, 0, 1], [1, 1, 1, 0], "old_lost"),
    ],
)
def test_verdict_preserves_each_previously_correct_probe(guarded, before, after, reason):
    assert guarded.verdict(before, after) == reason


def test_real_gate_uses_only_confirmed_evidence_and_honors_alarm(guarded):
    agent = prepare(guarded, guarded.Guarded(7))
    result = agent.cycle(CHANGE + [(2, 4, 0)] * 7)
    verdicts = set()
    for event in result["events"]:
        if not event["proposed"]:
            continue
        verdicts.add(event["verdict"])
        if event["verdict"] == "locked":
            assert "after" not in event
        else:
            assert event["verdict"] == guarded.verdict(event["before"], event["after"])
    assert {"commit", "locked", "target_wrong"} <= verdicts
    assert result["work"]["alarms"] == len(result["alarm_steps"]) > 0
    assert result["work"]["checks"] == 8 * (result["work"]["commits"] + result["work"]["rollbacks"])


@pytest.mark.parametrize("missing", ["opposite", "old"])
def test_one_unconfirmed_control_blocks_both_branches(guarded, missing):
    agent = prepare(guarded, guarded.Guarded(7))
    control = agent.evidence[3] if missing == "opposite" else agent.direct[1]
    control.observe(0, 1)
    assert control.count == 1 and control.candidate != control.label
    result = agent.cycle(CHANGE[:3])
    assert result["events"][0]["verdict"] == "incomplete_evidence"
    assert result["work"]["vetoes"] == 1
    assert not result["work"].get("checks") and not result["work"].get("lessons")


def test_streak_monitor_ignores_neutral_and_requires_fresh_consecutive_wins(guarded):
    monitor = guarded.Monitor()
    with pytest.raises(ValueError):
        monitor.observe(0.5)
    assert not any(monitor.observe(r) for r in (-1, None, -1, 0))
    assert not monitor.locked
    assert monitor.observe(-1) and monitor.locked
    assert not monitor.observe(-1)
    for reward in (1, -1, 1, None, 0):
        assert not monitor.observe(reward) and monitor.locked
    assert not monitor.observe(1) and not monitor.locked
