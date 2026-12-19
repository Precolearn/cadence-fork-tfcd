"""No weights or waiting. Exercise 10's policy isolation, logging, clocks and audit."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    m = importlib.import_module("benchmarks.tcfd.mission10")
    sessions, prompts = [], []

    class Clock:
        now = 1000
        ticks = 0
        stall = None

        def time(self):
            return self.now

        def sleep(self, seconds):
            self.ticks += 1
            self.now += seconds + (6 if self.stall == self.ticks else 0)

        monotonic = process_time = time

    clock = Clock()

    class Agent:
        def __init__(self, model, root, *, mode, seed, view, online):
            assert mode == "tcfd10" and seed == 21 and not online
            assert root.name == view and not list(root.iterdir())
            self.view, self.model, self.root = view, model, root
            self.native = SimpleNamespace(policy=SimpleNamespace(reads=0))
            self.i = 0
            sessions.append(self)

        def respond(self, text):
            prompts.append((self.view, text))
            self.i += 1
            clock.now += 0.5
            if self.view == "recent" and self.i == 2:
                self.model.generate(text)
                raise ValueError("model error")
            if self.view == "auto" and self.i == 1:
                self.model.generate(text)
                self.model.generate(text)
            read = {"anchored": 1, "recent": 0, "auto": self.i % 2}[self.view]
            self.native.policy.reads += read
            return dict(
                status="ok",
                reply=("0%", "32.18%", "39.79%")[self.i - 1],
                trace=[dict(tool="TCFD", origin="tool", reads=read)],
            )

    fake_model = SimpleNamespace(digest="fixture", generate=lambda text: "")
    monkeypatch.setitem(sys.modules, "benchmarks.tcfd.agent10", SimpleNamespace(Agent10=Agent))
    monkeypatch.setattr(m.model08, "load_model", lambda path: fake_model)
    monkeypatch.setattr(m, "time", clock)
    monkeypatch.setattr(m.mission08, "time", clock)
    monkeypatch.setattr(m.mission09, "HORIZONS", (1, 3))
    return m, sessions, prompts, clock


def test_scheduler_and_audit(setup, tmp_path):
    m, sessions, prompts, _ = setup
    report = m.run(tmp_path)
    assert report["format"] == "tcfd10-dialogue-v1"
    assert report["complete"] and report["strict_horizons"] == [1, 3]
    assert report == json.loads((tmp_path / "status.json").read_text())
    assert m.verify(tmp_path)["current"] == report["current"]
    assert len(sessions) == len({s.root for s in sessions}) == 3
    assert len({id(s.model) for s in sessions}) == 1
    assert prompts == [
        (view, m.mission08.question(n + 1)["text"])
        for n in range(3)
        for view in m.VIEWS[n:] + m.VIEWS[:n]
    ]
    recent, anchored, auto = (report["current"][v] for v in m.VIEWS)
    assert recent["errors"] == recent["violations"] == recent["calls"] == 1
    assert recent["at_risk"] == recent["losses"] == 1
    assert anchored["reads"] == anchored["opportunities"] == anchored["skipped"] == 3
    assert auto["reads"] == auto["calls"] == auto["skipped"] == 2
    assert auto["drift_rate"] == 0 and auto["at_risk"] == 2
    with pytest.raises(FileExistsError):
        m.run(tmp_path)


def test_missed_minute_preserves_only_continuous_prefix(setup, tmp_path):
    m, _, prompts, clock = setup
    clock.stall = 2
    report = m.run(tmp_path)
    assert report["state"] == "interrupted" and not report["complete"]
    assert report["gaps"][0]["after"] == 1 and len(prompts) == 3
    assert m.verify(tmp_path)["strict_horizons"] == [1]


def test_verifier_checks_frozen_sources_and_order(setup, tmp_path):
    m = setup[0]
    m.run(tmp_path)
    log = tmp_path / "dialogues.jsonl"
    lines = log.read_text().splitlines()
    row = json.loads(lines[1])
    row["order"].reverse()
    lines[1] = json.dumps(row)
    log.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="order"):
        m.verify(tmp_path)
    (tmp_path / "source" / "mission10.py").write_text("# different")
    with pytest.raises(ValueError, match="source mismatch"):
        m.verify(tmp_path)
