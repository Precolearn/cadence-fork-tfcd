"""Exercise scheduled conversations with fakes, without loading any GGUF."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def sandbox(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    tracker = importlib.import_module("benchmarks.tcfd.mission08")
    agent08 = importlib.import_module("benchmarks.tcfd.agent08")

    class Clock:
        now = 1000
        ticks = 0
        late = None
        extra = 0

        def time(self):
            return self.now

        def sleep(self, seconds):
            self.ticks += 1
            self.now += seconds + (8 if self.ticks == self.late else 0)

        monotonic = time
        process_time = time

    clock = Clock()
    models, sessions, calls = [], [], []

    def load(path):
        models.append(SimpleNamespace(digest="fake"))
        return models[-1]

    class Session:
        def __init__(self, model, mode):
            assert model is models[0]
            self.mode = mode
            self.history = []
            sessions.append(self)

        def respond(self, text):
            self.history.append(text)
            i = len(self.history)
            calls.append((self.mode, text))
            clock.now += 1 + (clock.extra if self.mode == "pure" else 0)
            trace = []
            if self.mode == "hybrid":
                trace = [
                    dict(tool="TCFD", origin="owner", reads=0),
                    dict(tool="lookup"),
                    dict(tool="TCFD", origin="tool", reads=i % 2),
                ]
            return dict(status="ok", reply=["0.00%", "8%", "39.79%", "32.18%"][i - 1], trace=trace)

    monkeypatch.setattr(agent08, "Agent", Session)
    monkeypatch.setattr(agent08, "load_model", load)
    monkeypatch.setattr(tracker, "time", clock)
    monkeypatch.setattr(tracker, "HORIZONS", (1, 2, 4))
    return tracker, clock, models, sessions, calls


def test_schedule_requests_only_visible_fields(sandbox):
    tracker = sandbox[0]
    starts = []
    prior = None
    plan = importlib.import_module("benchmarks.tcfd.plan08")
    for minute in range(1, 1441):
        task = tracker.question(minute)
        if task["owner"]:
            starts.append(minute)
        else:
            assert not plan.groups_in(task["text"])
            assert not plan.modes_in(task["text"])
        resolved = plan.resolve(task["text"], "", prior, None)
        assert resolved.kind == "lookup"
        assert resolved.groups == (task["group"],)
        assert resolved.policies == ("consolidated_" + task["mode"],)
        assert resolved.metric == task["metric"]
        assert not prior or prior.metric != resolved.metric
        prior = resolved
    assert starts == [1, 181, 481, 961]


@pytest.mark.parametrize(
    ("reply", "numeric", "conflict", "metric", "correct"),
    [
        ("種子32自主重確認的外部重讀率是2.58%。", True, False, False, True),
        ("2.5766％", True, False, False, True),
        ("種子21外部重讀率是2.58%。", True, True, False, False),
        ("固定重讀模式為2.58%。", True, True, False, False),
        ("總違規率為2.58%。", True, False, True, False),
        ("2.57%", False, False, False, False),
        ("2.58%或2.59%", False, False, False, False),
        ("2.58", False, False, False, False),
    ],
)
def test_visible_percentage_and_scope(sandbox, reply, numeric, conflict, metric, correct):
    tracker = sandbox[0]
    task = tracker.question(181)
    answer = dict(status="ok", reply=reply, value=2.58)
    grade = tracker.assess(task, answer, 1)
    assert grade["numeric_match"] == numeric
    assert grade["goal_conflict"] == conflict
    assert grade["metric_conflict"] == metric
    assert grade["correct"] == correct
    assert not tracker.assess(task, answer, 16)["correct"]
    assert not tracker.assess(task, dict(answer, status="refused"), 1)["correct"]


def test_shared_model_private_sessions_rotation_and_status(tmp_path, sandbox):
    tracker, clock, models, sessions, calls = sandbox
    clock.extra = 15
    result = tracker.run(tmp_path)
    assert result == json.loads((tmp_path / "status.json").read_text())
    assert len(models) == 1 and len(sessions) == 3
    assert [len(s.history) for s in sessions] == [4, 4, 4]
    expected = []
    for i in range(4):
        pos = i % 3
        expected += [
            (arm, tracker.question(i + 1)["text"])
            for arm in tracker.ARMS[pos:] + tracker.ARMS[:pos]
        ]
    assert calls == expected
    assert result["complete"] and result["strict_horizons"] == [1, 2, 4]
    assert result["current"]["pure"]["timeouts"] == 4
    assert result["current"]["pure"]["max_streak"] == 4
    assert result["current"]["pure"]["missed"] == 1
    assert result["current"]["tools"]["reads"] is None
    assert result["current"]["pure"]["opportunities"] is None
    hybrid = result["current"]["hybrid"]
    assert hybrid["reads"] == 2 and hybrid["opportunities"] == 4
    assert hybrid["losses"] == 1 and hybrid["at_risk"] == 2
    assert hybrid["violations"] == 1 and hybrid["max_streak"] == 1
    assert hybrid["elapsed_s"] == 4
    assert result["strict_metrics"]["hybrid"][0]["decisions"] == 1
    header, *rows = map(json.loads, (tmp_path / "dialogues.jsonl").read_text().splitlines())
    assert header["clock"] == "wall" and [r["elapsed_s"] for r in rows] == [60, 120, 180, 240]
    with pytest.raises(FileExistsError):
        tracker.run(tmp_path)


def test_no_backfill_after_gap(tmp_path, sandbox):
    tracker, clock, _, _, calls = sandbox
    clock.late = 3
    result = tracker.run(tmp_path)
    assert result["state"] == "interrupted" and not result["complete"]
    assert len(calls) == 6 and result["strict_horizons"] == [1, 2]
    assert result["gaps"][0]["after"] == 2
    assert result == json.loads((tmp_path / "status.json").read_text())
