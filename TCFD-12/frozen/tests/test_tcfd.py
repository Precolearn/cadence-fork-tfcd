"""Causal boundaries, topology and accounting in the TCFD experiment."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import cadence as cd

PATH = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/life.py"
spec = importlib.util.spec_from_file_location("tcfd_life", PATH)
assert spec and spec.loader
tcfd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tcfd)


def same_state(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_matched_stream_and_revisits():
    original = list(tcfd.world(13, 96))
    spaced = list(tcfd.world(13, 96, revisit=True))
    assert [name for name, _ in original] == ["direct"] * 3 + ["context"] * 4 + ["reversal"] * 4
    for (phase, batch), (_, mixed) in zip(original, spaced, strict=True):
        for i, (trial, other) in enumerate(zip(batch, mixed, strict=True), 1):
            cue, prompt, target = trial
            if phase == "direct":
                assert cue is None and prompt == target and other == trial
            else:
                assert prompt == 4 and cue in (2, 3)
                assert target == (cue - 2) ^ (phase == "reversal")
                assert other == ((None, cue - 2, cue - 2) if i % 16 == 0 else trial)
        perfect = "".join(str(trial[2]) for trial in mixed)
        result = tcfd.score(phase, mixed, perfect)
        assert result["trials"] == result["hits"] == (96 if phase == "direct" else 90)
        assert result["revisits"] == result["revisit_hits"] == 96 - result["hits"]


def test_growth_requires_witness_and_ambiguous_private_answers(monkeypatch):
    brain = tcfd.compose("tcfd", 0)
    paid = (2, 4, 0, 1)
    lost = (3, 4, 0, -1)
    work = Counter()
    for evidence in ([paid] * 4 + [lost], [paid, (3, 4, 1, -1)], [paid, (2, 4, 0, -1)]):
        assert tcfd.reconsider(brain, "tcfd", evidence, work) == (brain, None)
    assert not work

    # Strong, distinct private responses should keep the small anatomy.
    def distinct(brain, frames, work):
        return [np.eye(2)[frames[0] - 2]]

    monkeypatch.setattr(tcfd, "simulate", distinct)
    same, report = tcfd.reconsider(brain, "tcfd", [paid, lost], work)
    assert same is brain and not report["grow"]


def test_growth_preserves_acquired_state_and_starts_silent(tmp_path):
    life = tcfd.Life("tcfd", 0)
    life.cycle([(None, i % 2, i % 2) for i in range(8)])
    brain = life.brain
    before = brain.save(tmp_path / "before.npz")
    work = Counter()
    evidence = [(2, 4, 0, 1), (3, 4, 0, -1)]
    grown, report = tcfd.reconsider(brain, "tcfd", evidence, work)
    assert report["grow"] and work["private_sweeps"] > 0
    same_state(before, brain.save(tmp_path / "after.npz"))
    assert grown.arousal.age == brain.arousal.age > 0
    assert grown.connectome.synapses > brain.connectome.synapses
    assert grown.recall.capacity == 4
    assert tcfd.topology(grown)["active_read_weights"] == {"history": 0, "recall": 0, "next": 0}
    for cue in (0, 1):
        original = tcfd.simulate(brain, [cue], work)
        larger = tcfd.simulate(grown, [cue], work)
        np.testing.assert_allclose(larger, original, atol=1e-10)
    assert tcfd.reconsider(grown, "tcfd", evidence, work) == (grown, None)


def test_wait_and_checkpoint_keep_outcome_owner(tmp_path):
    life = tcfd.Life("full", 3)
    act = life.issue(4)
    life.execute(act, 1)
    owner = life.brain.decision_id
    life.sense(3)
    assert life.brain.decision_id == owner
    with pytest.raises(RuntimeError, match="pending"):
        tcfd.reconsider(life.brain, "tcfd", [], life.work)
    with pytest.raises(RuntimeError, match="pending"):
        life.execute(act, 0)
    path = life.brain.save(tmp_path / "brain.npz")
    outcome = tmp_path / "outcome.json"
    outcome.write_text(json.dumps(life.pending))
    other = tcfd.Life("full", 3)
    other.brain = cd.Brain.load(path, backend="cpu")
    other.pending = tuple(json.loads(outcome.read_text()))
    assert other.pending == (1.0 if act == 1 else -1.0, owner)
    assert other.issue(4) == life.issue(4)
    assert life.pending is other.pending is None
    assert life.work["outcomes"] == other.work["outcomes"] == 1
    same_state(life.brain.save(tmp_path / "a.npz"), other.brain.save(tmp_path / "b.npz"))


def test_cycle_counts_all_executions_and_separates_idle_proposal():
    life = tcfd.Life("compact", 0)
    report = life.cycle([(2, 4, 0), (3, 4, 1), (2, 4, 0)])
    work = report["work"]
    assert len(report["actions"]) == 3
    assert work["outcomes"] == work["executions"] == 4
    assert work["proposals"] == 5 and work["waits"] == 2
    assert work["aroused"] == work["proposals"]
    assert work["code_sweeps"] > 0 and work["wait_sweeps"] > 0
    assert work["graph_sweep_edges"] == report["before"]["synapses"] * (
        work["sweeps"] + work["learning_sweeps"] + work["wait_sweeps"]
    )
    assert life.pending is None and not life.brain.pending_feedback


def test_end_to_end_schedule_and_frozen_control(monkeypatch):
    monkeypatch.setattr(tcfd.energy, "read_packages", lambda: None)
    live = tcfd.run("tcfd", 2, trials=4)
    frozen = tcfd.run("frozen", 2, trials=4)
    assert [c["actions"] for c in live["cycles"][:3]] == [
        c["actions"] for c in frozen["cycles"][:3]
    ]
    assert frozen["old_skill"]["direct"] == frozen["old_skill"]["reversal"]
    assert tcfd.summary(live)["package_joules"] is None
    assert sum(c["work"]["outcomes"] for c in live["cycles"]) == 11 * 4 + 8
    for c in frozen["cycles"][3:]:
        assert c["work"]["private_sweeps"] > 0 and "updates" not in c["work"]


def test_matched_raw_controls_and_screen():
    small = tcfd.compose("raw_compact", 2)
    adaptive = tcfd.compose("raw", 2)
    full = tcfd.compose("raw_full", 2)
    assert tcfd.topology(small) == tcfd.topology(adaptive)
    assert small.learned_code is None and adaptive.learned_code is None
    np.testing.assert_array_equal(small.brain.weights, adaptive.brain.weights)
    assert tcfd.topology(adaptive.grow(**tcfd.RECALL)) == tcfd.topology(full)
    assert tcfd.reconsider(small, "raw_compact", [(2, 4, 0, 1), (3, 4, 0, -1)], Counter()) == (
        small,
        None,
    )

    row = tcfd.run("random", 1, trials=5)
    assert not tcfd.summary(row)["passes"]
    row["old_skill"] = {"direct": {"hits": 2}, "reversal": {"hits": 2}}
    for c in row["cycles"]:
        c["hits"] = 4
    assert tcfd.summary(row)["passes"]
    for key in row["old_skill"]:
        row["old_skill"][key]["hits"] = 1
        assert not tcfd.summary(row)["passes"]
        row["old_skill"][key]["hits"] = 2
    for i in (2, 6, 10):
        row["cycles"][i]["hits"] = 3
        assert not tcfd.summary(row)["passes"]
        row["cycles"][i]["hits"] = 4
