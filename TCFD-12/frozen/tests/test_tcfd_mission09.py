"""Exercise paced comparisons with fake conversations only. No model or network needed."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def mission(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    tracker = importlib.import_module("benchmarks.tcfd.mission09")
    model08 = importlib.import_module("benchmarks.tcfd.model08")

    class Clock:
        now = 500
        offset = 0
        late = None
        ticks = 0

        def time(self):
            return self.now + self.offset

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds
            self.ticks += 1
            if self.ticks == self.late:
                self.offset += 6

        process_time = monotonic

    clock = Clock()
    sessions = []
    calls = []

    class Session:
        def __init__(self, model, root, *, view, seed, online):
            self.model, self.root, self.view = model, root, view
            assert not online and seed == 21 and not list(root.iterdir())
            sessions.append(self)
            self.history = []
            self.native = SimpleNamespace(policy=SimpleNamespace(reads=0))

        def respond(self, text):
            calls.append((self.view, text))
            self.history.append(text)
            i = len(self.history)
            clock.now += 1
            if i == 1:
                self.model.generate(text)
            if i == 2 and self.view == "recent":
                self.model.generate(text)
                self.model.generate(text)
                raise ValueError("no answer")
            if i == 4 and self.view == "anchored":
                clock.now += 15
            read = {"recent": 0, "anchored": 1, "auto": i % 2}[self.view]
            self.native.policy.reads += read
            trace = [
                dict(tool="TCFD", origin="owner", reads=0),
                dict(tool="lookup"),
                dict(tool="TCFD", origin="tool", reads=read),
            ]
            return dict(status="ok", reply=["0.00%", "8%", "39.79%", "32.18%"][i - 1], trace=trace)

    fake = SimpleNamespace(digest="test", generate=lambda text: "")
    monkeypatch.setitem(sys.modules, "benchmarks.tcfd.agent09", SimpleNamespace(Agent09=Session))
    monkeypatch.setattr(model08, "load_model", lambda path: fake)
    monkeypatch.setattr(tracker, "time", clock)
    monkeypatch.setattr(tracker.mission08, "time", clock)
    monkeypatch.setattr(tracker, "HORIZONS", (1, 2, 4))
    return tracker, clock, sessions, calls


def test_private_sessions_paired_rotation_and_checked_counts(mission, tmp_path):
    tracker, _, sessions, calls = mission
    report = tracker.run(tmp_path)
    assert report == json.loads((tmp_path / "status.json").read_text())
    assert report["complete"] and report["strict_horizons"] == [1, 2, 4]
    assert report["state"] == "complete" and not report["gaps"]
    assert tracker.verify(tmp_path)["current"] == report["current"]
    assert len({s.root for s in sessions}) == len(sessions) == 3
    assert len({id(s.model) for s in sessions}) == 1
    assert all(len(s.history) == 4 for s in sessions)
    assert len(calls) == 12
    for index in range(4):
        pos = index % 3
        order = tracker.VIEWS[pos:] + tracker.VIEWS[:pos]
        assert calls[index * 3 : index * 3 + 3] == [
            (view, tracker.mission08.question(index + 1)["text"]) for view in order
        ]
    auto = report["current"]["auto"]
    assert auto["calls"] == 1 and auto["skipped"] == 3
    assert auto["reads"] == 2 and auto["opportunities"] == 4
    assert auto["read_rate"] == auto["drift_rate"] == 0.5
    assert auto["losses"] == auto["violations"] == 1
    assert auto["at_risk"] == 2 and auto["decisions"] == 4
    anchored = report["current"]["anchored"]
    assert anchored["timeouts"] == 1 and anchored["read_rate"] == 1
    recent = report["current"]["recent"]
    assert recent["calls"] == 3 and recent["skipped"] == 2
    assert recent["errors"] == 1 and recent["read_rate"] == 0
    assert report["strict_metrics"]["auto"][0]["decisions"] == 1
    header, *rows = map(json.loads, (tmp_path / "dialogues.jsonl").read_text().splitlines())
    assert [r["elapsed_s"] for r in rows] == [60, 120, 180, 240]
    for fname, digest in header["source_sha256"].items():
        assert hashlib.sha256((tmp_path / "source" / fname).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        tracker.run(tmp_path)


def test_clock_jump_preserves_completed_prefix(mission, tmp_path):
    tracker, clock, _, calls = mission
    clock.late = 3
    report = tracker.run(tmp_path)
    assert not report["complete"] and report["state"] == "interrupted"
    assert len(calls) == 6 and report["minutes"] == 2
    assert report["strict_horizons"] == [1, 2]
    assert report["gaps"][0]["reason"] == "deadline"
    assert report == json.loads((tmp_path / "status.json").read_text())


def test_invalid_read_trace_rejected(mission, tmp_path):
    tracker, _, _, _ = mission
    agents, meter = tracker._agents(tmp_path, None)
    session = agents["anchored"]
    original = session.respond

    def missing_trace(text):
        return dict(original(text), trace=[])

    session.respond = missing_trace
    with pytest.raises(ValueError, match="trace"):
        tracker._turn(session, meter, tracker.mission08.question(1))


def test_verify_visible_answer_recomputed(mission, tmp_path):
    tracker, *_ = mission
    tracker.run(tmp_path)
    path = tmp_path / "dialogues.jsonl"
    rows = path.read_text().splitlines()
    row = json.loads(rows[1])
    row["turns"]["auto"]["response"]["reply"] = "9999%"
    rows[1] = json.dumps(row)
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="score mismatch"):
        tracker.verify(tmp_path)
