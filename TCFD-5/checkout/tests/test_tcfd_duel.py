"""Boundary and measurement checks for matched reward streams."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/duel.py"
spec = importlib.util.spec_from_file_location("duel", PATH)
assert spec and spec.loader
duel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(duel)


def test_reversals_and_matched_exposures():
    blocked = list(duel.stream(12, False))
    spaced = list(duel.stream(12, True))
    assert len(blocked) == len(spaced) == 19
    assert blocked[:11] == list(duel.life.world(12, 96))
    rng = np.random.default_rng([12, 101])
    phases = ["direct"] * 3 + (["context"] * 4 + ["reversal"] * 4) * 2
    for expected, (phase, a), (label, b) in zip(phases, blocked, spaced, strict=True):
        assert phase == label == expected
        for i, (bit, x, y) in enumerate(zip(rng.integers(2, size=96), a, b, strict=True), 1):
            if phase == "direct":
                assert x == y == (None, bit, bit)
            else:
                assert x == (bit + 2, 4, int(bit) ^ int(phase == "reversal"))
                assert y == (x if i % 16 else (None, bit, bit))


@pytest.mark.parametrize("reusable", [False, True])
def test_park_weak_connections_then_recover_only_the_reserve(reusable):
    brain = duel.life.compose("raw_full", 0)
    reserve = duel.Reserve()
    c = brain.connectome
    mask = np.isin(c.pre, sum((c.populations[k] for k in ("recall", "next", "history")), ()))
    initial = brain.brain.efficacy.copy()
    initial[mask] = np.linspace(0.0001, 0.01, mask.sum())
    brain.brain.efficacy = initial
    weights = np.abs(brain.brain.weights)
    assert reserve.change(brain, 11, 100, reusable) is None
    report = reserve.change(brain, 10, 100, reusable)
    assert report == {"kind": "park", "edges": 144, "nonzero": 144}
    idx = reserve.index.copy()
    assert mask[idx].all() and not brain.learner.plastic_synapses[idx].any()
    for source in np.unique(c.pre[mask]):
        group = np.flatnonzero(c.pre == source)
        selected = np.intersect1d(idx, group)
        assert len(selected) == 8
        assert weights[selected].max() <= weights[np.setdiff1d(group, idx)].min()
    assert reserve.saved.size == (144 if reusable else 0)
    assert reserve.change(brain, 24, 100, reusable) is None
    brain.live(duel.life.ROWS[2])
    with pytest.raises(RuntimeError, match="awaits"):
        reserve.change(brain, 25, 100, reusable)
    brain.live(duel.life.ROWS[5], reward=[1.0], done=[True])
    brain.reset()
    assert not brain.brain.weights[idx].any()
    current = brain.brain.efficacy.copy()
    report = reserve.change(brain, 25, 100, reusable)
    if reusable:
        assert report["kind"] == "restore" and not reserve.index.size
        current[idx] = initial[idx]
        assert brain.learner.plastic_synapses[idx].all()
    else:
        assert report is None and not brain.learner.plastic_synapses[idx].any()
    np.testing.assert_array_equal(brain.brain.efficacy, current)


def test_same_feedback_timing_for_both_agents():
    pytest.importorskip("torch")
    batch = [(2, 4, 0), (3, 4, 1), (None, 1, 1), (2, 4, 0)]
    t, lm = duel.Participant("reuse", 0), duel.Participant("lm", 0)
    for agent in (t, lm):
        log = agent.cycle(batch)
        assert log["work"]["executions"] == log["work"]["outcomes"] == 5
        assert log["work"]["proposals"] == 6 and log["work"]["waits"] == 2
        assert agent.pending is None and len(log["actions"]) == 4
    assert lm.lm.pending is None and lm.lm.ledger()["updates"] == 4
    assert not t.brain.pending_feedback


def test_retention_gate_and_missing_energy(monkeypatch):
    monkeypatch.setattr(duel.energy, "read_packages", lambda: None)
    monkeypatch.setattr(duel, "stream", lambda *args: [("direct", [(None, 0, 0)])] * 19)
    with pytest.raises(RuntimeError, match="package interval"):
        duel.run("raw", 0, False, require_energy=True)
    result = duel.run("mature", 0, False)
    assert duel.summary(result)["package_j"] is None
    for episode in result["episodes"]:
        episode.update(hits=1, package_j=1.0, probe={"hits": 2})
        assert 0 < episode["step_factor"] <= 1
    assert duel.summary(result)["package_j"] == 19
    assert duel.summary(result)["passed"]
    result["episodes"][10]["probe"]["hits"] = 1
    result["episodes"][5]["package_j"] = None
    assert duel.summary(result)["package_j"] is None
    assert not duel.summary(result)["passed"]
