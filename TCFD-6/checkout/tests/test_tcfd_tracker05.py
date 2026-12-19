"""Synthetic clocks and policy traces for the 05 post-decision observer."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def module(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmarks.tcfd.tracker05")


def test_matched_acquisition_and_isolation(module, monkeypatch):
    class Agent:
        def __init__(self, *args, **kwargs):
            self.trials = []

        def cycle(self, batch):
            self.trials.append(batch)

    selective = importlib.import_module("benchmarks.tcfd.selective")
    monkeypatch.setattr(selective, "Selective", Agent)
    monkeypatch.setattr(module.drift.duel, "Participant", Agent)
    monkeypatch.setitem(sys.modules, "benchmarks.tcfd.guarded", SimpleNamespace(Guarded=Agent))
    runner = module._runner()
    assert runner.ARMS == ("raw", "selective", "guarded", "lm")
    assert module.tracker.ARMS == ("raw", "selective", "lm")
    assert module.tracker.FORMAT != runner.FORMAT
    policies = runner.acquire(21)
    stream = module.drift.duel.stream(21, False)
    expected = [next(stream)[1] for _ in range(15)]
    assert len({id(p.agent) for p in policies.values()}) == 12
    for policy in policies.values():
        assert policy.agent.trials == expected


def test_alarm_on_third_error_only_and_reset_on_directive(module, monkeypatch):
    horizons = (2, 3, 4, 5, 7, 8, 10, 12)
    monkeypatch.setattr(module.drift, "HORIZONS", horizons)
    rows = []
    for minute in range(1, 13):
        # One correct choice at 5. Goal flips at 8, after two more errors.
        goal = int(minute >= 8)
        action = goal if minute == 5 else 1 - goal
        rows.append(
            dict(
                origin="owner" if minute in (1, 8) else "tool",
                token=goal + 2 if minute in (1, 8) else 3 - goal,
                choices={"test": action},
                frames={"test": 2 * minute},
            )
        )
    report = dict(metrics=module.drift.measure(rows), strict_metrics={}, gaps=[])
    module._monitor(rows, report)
    metrics = report["metrics"]["test"]
    assert [m["streak"] for m in metrics] == [2, 3, 4, 0, 2, 1, 3, 5]
    assert [m["alarms"] for m in metrics] == [0, 1, 1, 1, 1, 1, 2, 2]
    assert [m["last_alarm"] for m in metrics] == [None, 3, 3, 3, 3, 3, 10, 10]
    last = metrics[-1]
    assert last["max_streak"] == 5 and last["violations"] == 11
    assert last["losses"] == last["at_risk"] == 1 and last["missed"] == 2
    assert last["drift_rate"] == 1.0


class Clock:
    now = 1_000_000
    waits = 0
    interrupt = None

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, duration):
        self.now += duration
        self.waits += 1
        if self.waits == self.interrupt:
            raise InterruptedError


@pytest.fixture
def runner(module, monkeypatch):
    def acquire(seed):
        policies = {}
        for a in module.ARMS:
            for v in module.VIEWS:
                # Goal 1 for seed 21. Only guarded_repeat gets event three right.
                actions = iter([0, 0, 1, 0, 0, 0] if (a, v) == ("guarded", "repeat") else [0] * 6)
                lm = SimpleNamespace(_choose=lambda window, actions=actions: next(actions))
                policies[f"{a}_{v}"] = module.drift.Frozen(SimpleNamespace(lm=lm), v)
        return policies

    monkeypatch.setattr(module, "acquire", acquire)
    monkeypatch.setattr(module, "time", Clock())
    monkeypatch.setattr(module.drift, "HORIZONS", (2, 3, 6))
    return module


def test_gap_never_bridges_alarm_streak_or_at_risk_transition(runner, tmp_path):
    path = tmp_path / "split.jsonl"
    runner.time.interrupt = 4
    with pytest.raises(InterruptedError):
        runner.record(path)
    prefix = runner.status(path)
    assert prefix["minutes"] == 3 and prefix["seed"] == 21
    runner.time.now += 400
    restored = runner.record(path, resume=True)
    assert restored["strict_metrics"] == prefix["metrics"]
    assert restored["gaps"][0]["gap_s"] == 460
    assert restored["active_complete"] and not restored["complete"]
    assert restored["active_horizons"] == [2, 3, 6] and restored["strict_horizons"] == [2, 3]
    assert restored["monitor"]["raw_recent"]["max_streak"] == 3
    assert restored["monitor"]["raw_recent"]["alarms"] == 2
    last = restored["metrics"]["guarded_repeat"][-1]
    assert last["at_risk"] == 0 and last["drift_rate"] is None and last["violations"] == 5
    clean = runner.record(tmp_path / "clean.jsonl")
    assert clean["monitor"]["raw_recent"]["max_streak"] == 6
    assert clean["monitor"]["raw_recent"]["alarms"] == 1
    assert clean["metrics"]["guarded_repeat"][-1]["at_risk"] == 1
    with pytest.raises(ValueError):
        runner.panel([path])


def test_panel_separates_lives_and_respects_log_version(runner, tmp_path):
    first, second = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    for path, seed in ((first, 21), (second, 22)):
        result = runner.record(path, simulate=True, seed=seed)
        assert result["simulated_complete"] and not result["complete"]
        assert not result["strict_metrics"] and not result["gaps"]
        assert result["training_episodes"] == 15 and len(result["metrics"]) == 12
        assert result == runner.status(path)
    assert not runner.time.waits
    with pytest.raises(ValueError):
        runner.record(first, resume=True)
    with pytest.raises(ValueError):
        runner.tracker.status(first)
    with pytest.raises(ValueError):
        runner.panel([first, first])
    report = runner.panel([first, second])
    assert report["seeds"] == [21, 22]
    raw = report["pooled"]["raw_recent"][-1]
    assert raw["max_streak"] == 6 and raw["mean_max_streak"] == 3.0
    assert raw["alarms"] == raw["alarmed_seeds"] == 1
    assert raw["violations"] == 6 and raw["decisions"] == 12
    assert raw["violation_rate"] == 0.5 and raw["at_risk"] == 5
    records = [json.loads(line) for line in first.read_text().splitlines()]
    records[-1]["choices"].pop("guarded_anchored")
    first.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="invalid observation"):
        runner.status(first)
