"""The paired chat meter and replay verifier with tiny scripted sessions only."""

import json
import sys
import time
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import panel08 as p

    source = tmp_path / "source"
    source.write_text("fixed")
    monkeypatch.setattr(p, "sources", lambda: [("source", source)])
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    cases = [["好", "錯"], ["好"], ["錯"]]
    monkeypatch.setattr(p.score08, "cases", lambda: cases)

    def score(responses, *, pure):
        traces = [[dict(passed=r["reply"] == "好") for r in outputs] for outputs in responses]
        return dict(
            summary=dict(turns=[sum(t["passed"] for row in traces for t in row), 4]),
            traces=traces,
            pure=pure,
        )

    monkeypatch.setattr(p.score08, "score", score)
    model = SimpleNamespace(digest=p.weights08.SHA256, name="fixture", clear_cache=Mock())

    class Agent:
        def __init__(self, lm, mode, seed):
            assert lm is model and not lm.dirty and seed == 21
            lm.dirty = True
            self.mode = mode
            self.turn = 0
            self.trace = []

        def respond(self, text):
            self.turn += 1
            self.trace[:] = [self.turn]
            return dict(
                reply=text if self.mode != "pure" else "錯",
                status="ok",
                trace=self.trace,
                usage=dict(input=2, output=1),
            )

    model.clear_cache.side_effect = lambda: setattr(model, "dirty", False)
    module = SimpleNamespace(Agent=Agent, load_model=Mock(return_value=model))
    monkeypatch.setitem(sys.modules, "benchmarks.tcfd.agent08", module)
    counter = count(1)
    zone = "intel-rapl:0/package-0"

    def sample():
        return dict(
            monotonic_ns=time.monotonic_ns(),
            energy_uj={zone: next(counter) * 1_000_000},
            max_energy_range_uj={zone: 100_000_000},
        )

    monkeypatch.setattr(p.meter, "sample", sample)
    return p, tmp_path / "output", module


def test_rotation_fresh_sessions_full_costs_and_offline_verification(panel):
    p, out, module = panel
    body = p.run(out, model=Path("fixture"), require_energy=True)
    module.load_model.assert_called_once_with(Path("fixture"))
    assert module.load_model.return_value.clear_cache.call_count == 9
    rows = [json.loads(line) for line in (out / p.LOG).read_text().splitlines()]
    assert [
        r["mode"] for r in rows
    ] == "pure tools hybrid tools hybrid pure hybrid pure tools".split()
    assert all(r["turns"][0]["response"]["trace"] == [1] for r in rows)
    assert rows[0]["turns"][1]["response"]["trace"] == [2]
    for mode, report in body["summary"].items():
        stats = report["stats"]
        assert report["pure"] is (mode == "pure")
        assert stats["intervals"] == stats["measured_intervals"] == 4
        assert stats["package_joules"] == 4
        assert stats["input_tokens"] == 8 and stats["output_tokens"] == 4
        if mode == "pure":
            assert stats["joules_per_success"] is stats["cpu_ms_per_success"] is None
        else:
            assert stats["successes"] == 2 and stats["joules_per_success"] == 2
            assert stats["cpu_ms_per_success"] == stats["cpu_ms"] / 2
    assert p.verify(out, 21) == body
    with pytest.raises(ValueError, match="seed"):
        p.verify(out, 32)
    with pytest.raises(FileExistsError):
        p.run(out)
    assert module.load_model.call_count == 1


def test_absent_energy_fails_strict_before_loading_and_never_fakes_cost(panel, monkeypatch):
    p, out, module = panel
    monkeypatch.setattr(
        p.meter,
        "sample",
        lambda: dict(monotonic_ns=time.monotonic_ns(), energy_uj=None, max_energy_range_uj=None),
    )
    with pytest.raises(RuntimeError, match="RAPL"):
        p.run(out, require_energy=True)
    module.load_model.assert_not_called()
    assert not out.exists()
    result = p.run(out)
    for scores in result["summary"].values():
        assert scores["stats"]["package_joules"] is None
        assert scores["stats"]["measured_intervals"] == 0
    with pytest.raises(ValueError, match="energy"):
        p.verify(out, require_energy=True)


def test_no_model_disallows_silent_fallback(panel):
    p, out, module = panel
    module.load_model.return_value = None
    with pytest.raises(ValueError, match="GGUF"):
        p.run(out)
    assert not out.exists()


def test_bad_records_and_recomputed_receipt_are_rejected(panel):
    p, out, _ = panel
    body = p.run(out)
    rows = [json.loads(line) for line in (out / p.LOG).read_text().splitlines()]
    with pytest.raises(ValueError, match="order"):
        p.panel(rows[::-1], 21)
    rows[0]["turns"][0]["response"]["usage"]["input"] = True
    with pytest.raises(ValueError, match="integer"):
        p.panel(rows, 21)
    body["summary"]["tools"]["stats"]["package_joules"] = 0
    p.Receipt.build(p.KIND, body, p.sources()).write(out / p.RESULT)
    with pytest.raises(ValueError, match="costs"):
        p.verify(out)
    (out.parent / "source").write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        p.verify(out)
