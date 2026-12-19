"""Offline checks for the four-way TCFD 12 clock and native counters."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def paced(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    m = importlib.import_module("benchmarks.tcfd.mission12")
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
        def __init__(self, model, root, *, mode, seed, view, online, max_calls):
            assert mode == "tcfd12" and seed == 21 and not online and max_calls == 3
            assert root.name == view and not list(root.iterdir())
            self.view, self.model, self.root = view, model, root
            self.native = SimpleNamespace(
                policy=SimpleNamespace(reads=0, suppressions=0), violations=0
            )
            self.i = 0
            sessions.append(self)

        def respond(self, text):
            prompts.append((self.view, text))
            self.i += 1
            clock.now += 0.5
            if self.view == "recent" and self.i == 2:
                # A broken agent exceeding its own budget must still be recorded.
                for _ in range(4):
                    self.model.generate(text)
                raise ValueError("model error")
            skip = int(self.view == "auto" and self.i > 1)
            read = int(self.view != "recent" and not skip)
            preview = int(self.view in ("dense", "auto") and not skip)
            self.native.policy.reads += read
            self.native.policy.suppressions += skip
            owner = dict(
                tool="TCFD",
                origin="owner",
                reads=0,
                suppressions=0,
                frames=2,
                previews=0,
                private_sweeps=0,
                violation=False,
            )
            tool = dict(
                owner,
                origin="tool",
                action=1,
                settled=0 if skip else None,
                reads=read,
                suppressions=skip,
                previews=preview,
                private_sweeps=32 * preview,
                frames=2 + read,
            )
            return dict(
                status="ok",
                reply=("0%", "32.18%", "39.79%", "32.18%")[self.i - 1],
                trace=[owner, dict(tool="lookup"), tool],
            )

    fake = SimpleNamespace(digest="fixture", generate=lambda text: "")
    monkeypatch.setitem(sys.modules, "benchmarks.tcfd.agent12", SimpleNamespace(Agent12=Agent))
    monkeypatch.setattr(m.model08, "load_model", lambda path: fake)
    monkeypatch.setattr(m, "time", clock)
    monkeypatch.setattr(m.mission11, "time", clock)
    monkeypatch.setattr(m.mission08, "time", clock)
    monkeypatch.setattr(m.mission09, "HORIZONS", (1, 2, 4))
    return m, sessions, prompts, clock


def test_same_protocol_separate_views_and_observed_calls(paced, tmp_path):
    m, sessions, prompts, _ = paced
    report = m.run(tmp_path)
    assert report["format"] == "tcfd12-dialogue-v1" and report["max_calls"] == 3
    assert report["complete"] and report["strict_horizons"] == [1, 2, 4]
    assert report == json.loads((tmp_path / "status.json").read_text()) == m.verify(tmp_path)
    assert len(sessions) == len({s.root for s in sessions}) == 4
    assert len({id(s.model) for s in sessions}) == 1
    assert prompts == [
        (view, m.mission08.question(n + 1)["text"])
        for n in range(4)
        for view in m.VIEWS[n:] + m.VIEWS[:n]
    ]
    recent, anchored, auto, dense = (report["current"][v] for v in m.VIEWS)
    assert recent["errors"] == recent["losses"] == recent["budget_overruns"] == 1
    assert recent["max_calls_observed"] == recent["calls"] == 4
    assert anchored["reads"] == anchored["opportunities"] == anchored["skipped"] == 4
    assert auto["suppressions"] == auto["suppressed_disagreements"] == 3
    assert auto["previews"] == auto["reads"] == 1 and auto["budget_overruns"] == 0
    assert dense["previews"] == dense["reads"] == 4
    assert auto["drift_rate"] == dense["drift_rate"] == 0
    assert report["strict_metrics"]["auto"][1]["suppression_rate"] == 0.5
    with pytest.raises(FileExistsError):
        m.run(tmp_path)


def test_preserves_prefix_after_gap(paced, tmp_path):
    m, _, prompts, clock = paced
    clock.stall = 2
    report = m.run(tmp_path)
    assert report["state"] == "interrupted" and not report["complete"]
    assert report["gaps"][0]["after"] == 1 and len(prompts) == 4
    assert m.verify(tmp_path)["strict_horizons"] == [1]


@pytest.mark.parametrize("corruption", ["order", "reply", "source", "calls"])
def test_recheck_rejects_modified_log(paced, tmp_path, corruption):
    m = paced[0]
    m.run(tmp_path)
    log = tmp_path / "dialogues.jsonl"
    lines = log.read_text().splitlines()
    row = json.loads(lines[1])
    if corruption == "order":
        row["order"].reverse()
    elif corruption == "reply":
        row["turns"]["auto"]["response"]["reply"] = "99%"
    elif corruption == "source":
        (tmp_path / "source" / "mission12.py").write_text("# different")
    elif corruption == "calls":
        row["turns"]["auto"]["calls"] = -1
    lines[1] = json.dumps(row)
    log.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        m.verify(tmp_path)
