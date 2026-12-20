"""Synthetic acquisition, clocks and actions only. No training or paced study runs."""

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    now = 50_000
    sleeps = 0
    interrupt = None

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.sleeps += 1
        self.now += seconds
        if self.interrupt == self.sleeps:
            raise InterruptedError


@pytest.fixture
def sandbox(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(ROOT))
    package = importlib.import_module("benchmarks.tcfd")
    module = importlib.import_module("benchmarks.tcfd.tracker06")
    acquired = []

    class Agent:
        def __init__(self, arm, seed):
            acquired.append(self)
            self.arm = arm
            self.seed = seed
            self.trials = []
            self.lm = SimpleNamespace(_choose=lambda window: 0)

        def cycle(self, batch):
            self.trials.append(batch)

    class GoalFrozen(module.drift.Frozen):
        def __init__(self, agent, view, *, enabled):
            super().__init__(agent, view)
            self.enabled = enabled

        def step(self, origin, token):
            super().step(origin, token)
            return int(self.enabled)

    monkeypatch.setattr(module.drift.duel, "Participant", Agent)
    models = dict(
        adaptive=SimpleNamespace(Adaptive=lambda seed: Agent("adaptive", seed)),
        guarded=SimpleNamespace(Guarded=lambda seed: Agent("guarded", seed)),
        selective=SimpleNamespace(Selective=lambda seed, repair: Agent("selective", seed)),
        goal06=SimpleNamespace(GoalFrozen=GoalFrozen),
    )
    for name, model in models.items():
        monkeypatch.setattr(package, name, model, raising=False)
    monkeypatch.setattr(module.drift, "HORIZONS", (2, 3, 6))
    monkeypatch.setattr(module, "time", Clock())
    return module, acquired


def test_acquire_once_and_ablate_only_after_training(sandbox):
    module, acquired = sandbox
    policies = module.acquire(21)
    assert [p.arm for p in acquired] == ["raw", "selective", "guarded", "adaptive", "lm"]
    stream = module.drift.duel.stream(21, False)
    expected = [next(stream)[1] for _ in range(15)]
    assert all(p.seed == 21 and p.trials == expected for p in acquired)
    assert len({id(p.agent) for p in policies.values()}) == 12
    for name, policy in policies.items():
        arm, view = name.split("_")
        assert view in ("recent", "anchored") and policy.view == view
        assert policy.agent.trials == expected
        if arm in ("adaptive", "disabled"):
            assert policy.agent.arm == "adaptive" and policy.enabled == (arm == "adaptive")
        else:
            assert type(policy) is module.drift.Frozen and policy.agent.arm == arm
    policies["disabled_recent"].agent.trials.clear()
    assert policies["adaptive_recent"].agent.trials == expected


def test_repeatable_simulations_and_distinct_versions(sandbox, tmp_path):
    module, _ = sandbox
    path, repeated, other = (tmp_path / f"sim{i}.jsonl" for i in range(3))
    result = module.record(path, seed=21, simulate=True)
    assert module.record(repeated, seed=21, simulate=True) == result == module.status(path)
    assert path.read_bytes() == repeated.read_bytes()
    assert result["training_episodes"] == 15 and result["simulated_complete"]
    assert not result["complete"] and not result["strict_metrics"]
    assert not module.time.sleeps
    for name, rows in result["metrics"].items():
        assert rows[-1]["frames"] == (12 if name.endswith("_recent") else 17)
        assert rows[-1]["violations"] == (0 if name.startswith("adaptive_") else 6)
    with pytest.raises(ValueError, match="distinct"):
        module.panel([path, repeated])
    with pytest.raises(ValueError):
        module.record(path, resume=True)
    module.record(other, seed=22, simulate=True)
    pooled = module.panel([path, other])["pooled"]
    assert len(pooled) == 12
    assert pooled["disabled_recent"][-1]["alarms"] == 1
    assert pooled["adaptive_anchored"][-1]["decisions"] == 12
    assert pooled["adaptive_recent"][-1]["violation_rate"] == 0.5
    assert module.tracker05.VIEWS == ("recent", "anchored", "repeat")
    with pytest.raises(ValueError, match="header"):
        module.tracker05.status(path)
    with pytest.raises(ValueError, match="header"):
        module.tracker05.tracker.status(path)
    altered = path.read_text().replace(module.FORMAT, module.tracker05.FORMAT)
    path.write_text(altered)
    with pytest.raises(ValueError, match="header"):
        module.status(path)
    with pytest.raises(ValueError, match="header"):
        module.record(path, resume=True)
    assert path.read_text() == altered


def test_status_without_loading_training_code(sandbox, tmp_path):
    module, _ = sandbox
    path = tmp_path / "sim.jsonl"
    module.record(path, seed=21, simulate=True)
    command = """
import sys
from benchmarks.tcfd import tracker06
report = tracker06.status(sys.argv[1])
assert report["minutes"] == 6
assert len(report["monitor"]) == 12
assert not {"torch", "benchmarks.tcfd.adaptive", "benchmarks.tcfd.goal06"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", command, str(path)], cwd=ROOT, check=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["frames"]["disabled_anchored"] -= 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="invalid observation"):
        module.status(path)


def test_gap_replay_validates_and_resets_passive_streaks(sandbox, tmp_path):
    module, _ = sandbox
    path = tmp_path / "interrupted.jsonl"
    module.time.interrupt = 4
    with pytest.raises(InterruptedError):
        module.record(path, seed=21)
    prefix = module.status(path)
    assert prefix["monitor"]["disabled_recent"]["alarms"] == 1
    assert prefix["monitor"]["adaptive_recent"]["alarms"] == 0
    records = [json.loads(line) for line in path.read_text().splitlines()]
    bad = tmp_path / "bad.jsonl"
    records[-1]["choices"]["adaptive_recent"] ^= 1
    bad.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="replay mismatch"):
        module.record(bad, resume=True)
    module.time.now += 300
    restored = module.record(path, resume=True)
    assert restored["strict_metrics"] == prefix["metrics"]
    assert restored["gaps"][0]["gap_s"] == 360 and restored["active_elapsed_s"] == 360
    assert restored["strict_horizons"] == [2, 3] and restored["active_horizons"] == [2, 3, 6]
    assert not restored["complete"] and restored["active_complete"]
    assert restored["monitor"]["disabled_recent"]["alarms"] == 2
    assert restored["monitor"]["disabled_recent"]["max_streak"] == 3
    assert restored["metrics"]["adaptive_recent"][-1]["at_risk"] == 4
    assert module.time.sleeps == 7
    with pytest.raises(ValueError):
        module.panel([path])
