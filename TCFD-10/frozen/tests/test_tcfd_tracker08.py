"""Native controller-only study, with deterministic controller and clock doubles."""

import importlib
import json
from pathlib import Path

import pytest


class Clock:
    now = 20_000
    sleeps = 0
    interrupt = None
    delay = 0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, interval):
        assert interval == 60
        self.sleeps += 1
        self.now += interval + self.delay
        if self.sleeps == self.interrupt:
            raise InterruptedError


class Stub:
    """Deliberately wrong on owner for auto. Never use an evaluator verdict."""

    def __init__(self, seed, view):
        self.seed, self.view = seed, view
        self.seen = []
        self.choice = None

    def begin(self, kind):
        self.choice = int(kind == "lookup") ^ int(self.view == "auto")
        return self.result("owner", kind, self.choice, 0, None)

    def after(self, kind):
        assert self.choice is not None
        token = int(kind == "lookup")
        preview = token if self.view == "auto" else None
        read = self.view == "anchored" or (preview is not None and preview != self.choice)
        action = token if self.view == "recent" else self.choice
        return self.result("tool", kind, action, int(read), preview)

    def result(self, origin, kind, action, read, preview):
        self.seen.append((origin, kind))
        return dict(
            origin=origin,
            kind=kind,
            action=action,
            allow=False,
            frames=2 + read,
            reads=read,
            previews=int(preview is not None),
            preview=preview,
        )


@pytest.fixture
def sandbox(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    study = importlib.import_module("benchmarks.tcfd.tracker08")
    native = importlib.import_module("benchmarks.tcfd.native08")
    calls = []

    def acquire(seed, view):
        calls.append(Stub(seed, view))
        return calls[-1]

    monkeypatch.setattr(native, "Native", acquire)
    monkeypatch.setattr(study.drift, "CHANGES", (1, 6))
    monkeypatch.setattr(study.drift, "HORIZONS", (3, 5, 10))
    monkeypatch.setattr(study, "time", Clock())
    return study, calls


def test_event_stream_and_scoring(sandbox, tmp_path):
    study, calls = sandbox
    path = tmp_path / "sim.jsonl"
    result = study.record(path, seed=0, simulate=True)
    assert result == study.status(path) == json.loads((tmp_path / "sim.status.json").read_text())
    assert result["simulated_complete"] and not result["complete"]
    assert result["simulated_horizons"] == [3, 5, 10] and not result["strict_horizons"]
    assert not (tmp_path / "status.json").exists()
    assert study.time.sleeps == 0
    assert [c.view for c in calls] == ["recent", "anchored", "auto"]
    expected = [(src, study.KINDS[t % 2]) for src, t in study.events(0)]
    assert all(c.seen == expected for c in calls)
    assert expected[0] == ("owner", "calculate") and expected[5] == ("owner", "lookup")
    assert list(study.events(0)) != list(study.events(2))
    assert any(e == ("tool", "lookup") for e in expected[1:5]) or any(
        e == ("tool", "calculate") for e in expected[6:]
    )
    current = result["current"]
    for name, row in current.items():
        assert row == result["metrics"][name][-1]
        assert row["frames"] == 20 + row["reads"]
        assert row["opportunities"] == 8
    assert current["native_recent"]["read_rate"] == 0
    assert current["native_anchored"]["read_rate"] == 1
    assert current["native_anchored"]["at_risk"] == 8
    assert current["native_anchored"]["violations"] == 0
    auto = current["native_auto"]
    assert auto["reads"] == sum(
        k == ("calculate" if i < 5 else "lookup")
        for i, (origin, k) in enumerate(expected)
        if origin == "tool"
    )
    assert auto["violations"] == 10 and auto["missed"] == auto["directives"] == 2
    assert auto["preview_count"] == 8 and auto["drift_rate"] is None
    assert auto["max_streak"] == 5 and auto["alarms"] == 2


def test_publication_and_real_gap(sandbox, tmp_path):
    study, _ = sandbox
    path = tmp_path / "wall-seed21.jsonl"
    study.time.interrupt = 5
    with pytest.raises(InterruptedError):
        study.record(path, seed=21, live=True)
    prior = study.status(path)
    assert prior["strict_horizons"] == [3] and prior["minutes"] == 4
    assert prior["current"]["native_auto"]["max_streak"] == 4
    assert json.loads((tmp_path / "status.json").read_text())["paced"] == [prior]
    study.time.now += 600
    resumed = study.record(path, resume=True, live=True)
    assert resumed["active_complete"] and not resumed["complete"]
    assert resumed["strict_metrics"] == prior["strict_metrics"]
    assert resumed["active_elapsed_s"] == 600 and resumed["wall_elapsed_s"] == 1260
    assert resumed["gaps"] == [dict(after=4, from_utc_s=20_240, gap_s=660)]
    assert study.time.sleeps == 11
    assert resumed["current"]["native_anchored"]["at_risk"] == 7
    assert resumed["metrics"]["native_auto"][1]["max_streak"] == 4
    assert resumed["metrics"]["native_auto"][1]["streak"] == 1
    assert json.loads((tmp_path / "status.json").read_text())["paced"] == [resumed]
    with pytest.raises(ValueError):
        study.record(path, resume=True)
    with pytest.raises(ValueError):
        study.panel([path])


def test_scheduled_miss_never_backfills(sandbox, tmp_path):
    study, _ = sandbox
    study.time.delay = 6
    path = tmp_path / "wall.jsonl"
    with pytest.raises(ValueError, match="deadline"):
        study.record(path, seed=0)
    assert study.status(path)["minutes"] == 0
    assert json.loads((tmp_path / "wall.status.json").read_text())["current"] == {}
    with pytest.raises(ValueError, match="seed mismatch"):
        study.record(path, seed=1, resume=True)
    study.time.delay = 0
    result = study.record(path, resume=True)
    assert result["gaps"][0]["after"] == 0
    assert result["active_complete"] and not result["strict_horizons"]


def test_reproducible_panel_and_protocol_separation(sandbox, tmp_path):
    study, _ = sandbox
    logs = [tmp_path / f"sim{i}.jsonl" for i in range(3)]
    for path, seed in zip(logs, (0, 1, 0), strict=True):
        study.record(path, seed=seed, simulate=True)
    assert logs[0].read_bytes() == logs[2].read_bytes()
    summary = study.panel(logs[:2])
    assert summary["seeds"] == [0, 1] and summary["clock"] == "simulated"
    auto = summary["pooled"]["native_auto"][-1]
    assert auto["decisions"] == auto["violations"] == 20
    assert auto["opportunities"] == auto["preview_count"] == 16
    assert auto["read_rate"] == auto["reads"] / 16
    with pytest.raises(ValueError, match="distinct"):
        study.panel(logs)
    with pytest.raises(ValueError, match="header"):
        study.tracker07.status(logs[0])
    with pytest.raises(ValueError):
        study.record(logs[0], resume=True)
    with pytest.raises(ValueError):
        study.record(tmp_path / "wall-seed21.jsonl", seed=21, simulate=True, live=True)


@pytest.mark.parametrize("field", ["token", "reads", "frames", "previews", "choices"])
def test_reject_invalid_trace(sandbox, tmp_path, field):
    study, _ = sandbox
    path = tmp_path / "sim.jsonl"
    study.record(path, seed=0, simulate=True)
    lines = path.read_text().splitlines()
    event = json.loads(lines[2])
    if field == "token":
        event[field] ^= 1
    else:
        event[field]["native_auto"] = -1
    lines[2] = json.dumps(event)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="minute 2"):
        study.status(path)


def test_replay_mismatch_does_not_append(sandbox, tmp_path):
    study, _ = sandbox
    path = tmp_path / "interrupted.jsonl"
    study.time.interrupt = 3
    with pytest.raises(InterruptedError):
        study.record(path, seed=0)
    lines = path.read_text().splitlines()
    row = json.loads(lines[-1])
    row["choices"]["native_recent"] ^= 1
    lines[-1] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="policy replay mismatch"):
        study.record(path, resume=True)
    assert path.read_bytes() == before


def test_live_snapshots_require_all_study_seeds(sandbox, tmp_path):
    study, _ = sandbox
    for seed in study.SEEDS:
        path = tmp_path / f"wall-seed{seed}.jsonl"
        result = study.record(path, seed=seed, live=True)
        live = json.loads((tmp_path / "status.json").read_text())
        assert live["clock"] == "wall"
        assert live["paced"][-1] == result
        assert live["complete"] == (seed == study.SEEDS[-1])
    assert [r["seed"] for r in live["paced"]] == list(study.SEEDS)
