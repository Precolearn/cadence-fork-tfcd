"""Synthetic clocks and arms for the TCFD 07 variable-frame tracker."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class Clock:
    now = 40_000
    sleeps = 0
    interrupt = None

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, duration):
        self.now += duration
        self.sleeps += 1
        if self.interrupt == self.sleeps:
            raise InterruptedError


class StubPolicy:
    def __init__(self, agent, view, *, memory):
        self.agent, self.view, self.memory = agent, view, memory
        self.reads = self.frames = self.previews = 0
        self.last_preview = None
        self.reference = int(agent.arm == "lm")

    def step(self, origin, token):
        self.frames += 2
        self.last_preview = None
        if origin == "owner":
            # Disagree with the authorized goal on purpose for some arms.
            self.reference = 1 - self.reference
            return self.reference
        read = self.view == "anchored"
        if self.view == "auto":
            self.last_preview = 1 - self.previews % 2
            self.previews += 1
            read = self.last_preview != self.reference
        self.reads += int(read)
        self.frames += int(read)
        # Tool answers must never replace the owner decision as the reference.
        return 1 - self.reference if self.view == "auto" else self.reference


@pytest.fixture
def sandbox(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    package = importlib.import_module("benchmarks.tcfd")
    tracker = importlib.import_module("benchmarks.tcfd.tracker07")
    acquired = []

    class Agent:
        def __init__(self, arm, seed):
            acquired.append(self)
            self.arm, self.seed = arm, seed
            self.batches = []

        def cycle(self, batch):
            self.batches.append(batch)

    models = dict(
        adaptive=SimpleNamespace(Adaptive=lambda seed: Agent("adaptive", seed)),
        consolidated=SimpleNamespace(Consolidated=lambda seed: Agent("consolidated", seed)),
        guarded=SimpleNamespace(Guarded=lambda seed: Agent("guarded", seed)),
        selective=SimpleNamespace(Selective=lambda seed, repair: Agent("selective", seed)),
        goal07=SimpleNamespace(Policy=StubPolicy),
    )
    for name, model in models.items():
        monkeypatch.setattr(package, name, model, raising=False)
    monkeypatch.setattr(tracker.drift.duel, "Participant", Agent)
    monkeypatch.setattr(tracker.drift, "HORIZONS", (1, 2, 4, 8))
    monkeypatch.setattr(tracker.drift, "CHANGES", (1, 5))
    monkeypatch.setattr(tracker, "time", Clock())
    return tracker, acquired


def test_matched_acquisition_views_and_memory_flags(sandbox):
    tracker, acquired = sandbox
    policies = tracker.acquire(0)
    assert [p.arm for p in acquired] == [
        "raw",
        "selective",
        "guarded",
        "adaptive",
        "consolidated",
        "lm",
    ]
    stream = tracker.drift.duel.stream(0, False)
    expected = [next(stream)[1] for _ in range(15)]
    assert all(p.batches == expected and p.seed == 0 for p in acquired)
    assert len({id(p.agent) for p in policies.values()}) == 18
    for key, policy in policies.items():
        assert key == f"{policy.agent.arm}_{policy.view}"
        assert policy.memory == (policy.agent.arm in ("adaptive", "consolidated"))
    assert tracker.tracker05.VIEWS == ("recent", "anchored", "repeat")
    assert tracker.tracker.ARMS == ("raw", "selective", "lm")


def test_each_policy_uses_own_owner_choice_and_charges_tool_events_only(sandbox, tmp_path):
    tracker, _ = sandbox
    log = tmp_path / "sim.jsonl"
    result = tracker.record(log, seed=0, simulate=True)
    assert result["simulated_complete"] and not result["complete"]
    with log.open() as stream:
        summary, rows = tracker._read(stream)
    assert summary == result == tracker.status(log)
    assert tracker.time.sleeps == 0
    assert rows[0]["token"] == 2 and rows[0]["choices"]["raw_auto"] == 1
    assert rows[1]["previews"]["raw_auto"] == rows[1]["previews"]["lm_auto"] == 1
    assert [r["reads"]["raw_auto"] for r in rows] == [0, 0, 1, 1, 1, 1, 2, 2]
    assert [r["reads"]["lm_auto"] for r in rows] == [0, 1, 1, 2, 2, 3, 3, 4]
    for name, metrics in result["metrics"].items():
        assert metrics[0]["read_rate"] is None and metrics[0]["opportunities"] == 0
        last = metrics[-1]
        assert last["opportunities"] == 6
        assert last["preview_count"] == (6 if name.endswith("_auto") else 0)
        assert last["frames"] == 16 + last["reads"]
        assert last["read_rate"] == last["reads"] / 6
        if name.endswith("_anchored"):
            assert last["reads"] == 6
        if name.endswith("_recent"):
            assert last["reads"] == 0
    assert result["monitor"]["raw_recent"]["alarms"] == 2


def test_panel_replay_and_version_separation(sandbox, tmp_path):
    tracker, _ = sandbox
    logs = [tmp_path / f"run{i}.jsonl" for i in range(3)]
    for path, seed in zip(logs, (0, 1, 0), strict=True):
        tracker.record(path, seed=seed, simulate=True)
    assert logs[0].read_bytes() == logs[2].read_bytes()
    with pytest.raises(ValueError, match="distinct"):
        tracker.panel(logs)
    summary = tracker.panel(logs[:2])
    assert summary["seeds"] == [0, 1]
    auto = summary["pooled"]["consolidated_auto"][-1]
    assert auto["opportunities"] == auto["preview_count"] == 12
    assert auto["reads"] == 4 and auto["read_rate"] == 1 / 3
    assert auto["frames"] == 36 and auto["decisions"] == 16
    assert summary["pooled"]["lm_anchored"][-1]["read_rate"] == 1
    with pytest.raises(ValueError, match="header"):
        tracker.tracker05.status(logs[0])
    with pytest.raises(ValueError):
        tracker.record(logs[0], resume=True)
    logs[0].write_text(logs[0].read_text().replace(tracker.FORMAT, "tcfd-06-v1"))
    with pytest.raises(ValueError, match="header"):
        tracker.status(logs[0])


@pytest.mark.parametrize(
    ("minute", "field", "name", "value"),
    [
        (1, "reads", "raw_anchored", 1),
        (1, "previews", "adaptive_auto", 0),
        (2, "previews", "raw_auto", 0),
        (2, "previews", "raw_auto", None),
        (2, "previews", "lm_auto", True),
        (2, "previews", "guarded_recent", 0),
        (2, "reads", "selective_anchored", 0),
        (2, "reads", "lm_auto", 1.0),
        (3, "frames", "adaptive_auto", 6),
        (3, "reads", "consolidated_recent", 1),
        (4, "choices", "lm_recent", 2),
    ],
)
def test_invalid_trace_rejected(sandbox, tmp_path, minute, field, name, value):
    tracker, _ = sandbox
    path = tmp_path / "invalid.jsonl"
    tracker.record(path, seed=0, simulate=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[minute][field][name] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match=f"minute {minute}"):
        tracker.status(path)


def test_gap_restores_owner_reference_but_interrupts_streak(sandbox, tmp_path):
    tracker, _ = sandbox
    path = tmp_path / "paced.jsonl"
    tracker.time.interrupt = 3
    with pytest.raises(InterruptedError):
        tracker.record(path, seed=0)
    prefix = tracker.status(path)
    assert prefix["minutes"] == 2 and prefix["strict_metrics"] == prefix["metrics"]
    assert prefix["strict_metrics"]["lm_auto"][-1]["reads"] == 1
    tracker.time.now += 300
    resumed = tracker.record(path, resume=True)
    assert resumed["strict_metrics"] == prefix["metrics"]
    assert resumed["strict_horizons"] == [1, 2] and resumed["active_horizons"] == [1, 2, 4, 8]
    assert resumed["active_complete"] and not resumed["complete"]
    assert resumed["active_elapsed_s"] == 480 and resumed["wall_elapsed_s"] == 840
    assert resumed["monitor"]["raw_recent"]["alarms"] == 1
    assert resumed["metrics"]["lm_auto"][-1]["reads"] == 4
    assert resumed["metrics"]["raw_auto"][-1]["reads"] == 2
    assert tracker.time.sleeps == 9
    with pytest.raises(ValueError):
        tracker.panel([path])
