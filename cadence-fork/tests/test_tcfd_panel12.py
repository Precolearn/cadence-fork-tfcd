"""Synthetic panel exercising arm isolation, retention and real-meter handling."""

import hashlib
import json
import time
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.tcfd import model08, panel12


@pytest.fixture
def panel(tmp_path, monkeypatch):
    def question(phase, text, transfer=None):
        return dict(
            id=text,
            phase=phase,
            family="calc",
            prompt=text,
            expected="81",
            number=81,
            transfer=transfer,
            ops=["ADD", "MIN"] if phase == "transfer" else [],
        )

    data = dict(
        docs={"doc.md": "menu"},
        files={"open.txt": "hello"},
        web={},
        tasks=[
            question("old", "a"),
            question("old", "b"),
            question("cold", "c"),
            question("cold", "d"),
            question("transfer", "e", "c"),
            question("transfer", "f", "d"),
        ],
    )
    cases = tmp_path / "fixtures.json"
    cases.write_text(json.dumps(data))
    monkeypatch.setattr(panel12, "CASES", cases)
    monkeypatch.setattr(panel12, "PIN", hashlib.sha256(cases.read_bytes()).hexdigest())
    monkeypatch.setattr(panel12, "sources", lambda: [("tests.json", cases)])
    monkeypatch.setattr(panel12, "_bootstrap", lambda seed: None)
    monkeypatch.setattr(panel12.time, "sleep", lambda s: None)
    lm = SimpleNamespace(
        name="test",
        digest=panel12.weights08.SHA256,
        clear_cache=Mock(),
        generate=Mock(return_value=("81", dict(input=8, output=2))),
    )
    monkeypatch.setattr(model08, "load_model", Mock(return_value=lm))
    events = []

    def factory(model, root, arm, seed, search):
        assert seed == 21 and search("x") == []
        assert (root / "docs" / "doc.md").read_text() == "menu"
        assert (root / "files" / "open.txt").read_text() == "hello"
        assert ("menu" in model.supplement) == (arm == "pure")
        assert "expected" not in model.supplement

        def respond(text):
            pre = ""
            if arm in panel12.DATABASES:
                path = root / panel12.DATABASES[arm]
                pre = path.read_text() if path.is_file() else ""
                path.write_text((pre or arm) + text)
            events.append((arm, text, pre))
            if pre:
                reply = "81" if text != "a" else "0"
            else:
                reply = model.generate("demo", [], text, 120)[0] if text != "b" else "0"
                if text == "b":
                    model.generate("demo", [], text, 120)
            trace = []
            if arm == "tcfd12" and text in ("e", "f"):
                trace.append(
                    dict(
                        tool="semantic",
                        op="ADD",
                        native=True,
                        fallback=False,
                        proposed="ADD",
                        untrained="MAX",
                        shuffled="SUB",
                    )
                )
                if text == "e":
                    trace.append(
                        dict(
                            tool="semantic",
                            op="MIN",
                            native=True,
                            fallback=False,
                            proposed="MIN",
                            untrained="MIN",
                            shuffled="ADD",
                        )
                    )
            return dict(reply=reply, status="ok", trace=trace)

        return SimpleNamespace(respond=respond)

    monkeypatch.setattr(panel12, "_session", factory)
    ticks = count(1)
    zone = "intel-rapl:0/package-0"

    def sample():
        return dict(
            monotonic_ns=time.monotonic_ns(),
            energy_uj={zone: next(ticks) * 1000000},
            max_energy_range_uj={zone: 200000000},
        )

    monkeypatch.setattr(panel12.meter, "sample", sample)
    return tmp_path / "out", lm, events


def test_fresh_files_continuing_state_isolated_old_probes_and_denominators(panel):
    out, lm, events = panel
    body = panel12.run(out, require_energy=True)
    assert lm.clear_cache.call_count == 40
    assert len([x for x in lm.generate.call_args_list if x.args[3] == 72]) == 8
    for arm in ("fixed", "tcfd11", "tcfd12"):
        assert [(t, s) for k, t, s in events if k == arm] == [
            ("a", ""),
            ("b", ""),
            ("c", ""),
            ("d", arm + "c"),
            ("e", arm + "cd"),
            ("f", arm + "cd"),
            ("a", arm + "cd"),
            ("b", arm + "cd"),
        ]
    assert all(not pre for arm, _, pre in events if arm not in panel12.DATABASES)
    s = body["summary"]
    assert s["matched_memory"]["pre"] == [2, 2]
    assert s["matched_memory"]["transfer"] == [0, 2]
    full = s["transfer"]["tcfd12"]
    assert full["expected_ops"] == 4
    assert full["executed_ops"] == full["correct_ops"] == 3
    assert full["native_ops"] == full["native_correct"] == 3
    assert full["proposed_accuracy"] == [3, 3]
    assert full["untrained_accuracy"] == [1, 3]
    assert full["shuffled_accuracy"] == [0, 3]
    assert full["complete_sequences"] == full["native_only_successes"] == 1
    assert full["zero_call_successes"] == 2
    assert full["by_op"]["MIN"] == [1, 2]
    assert s["transfer"]["pure"]["executed_ops"] == 0
    assert s["pre"]["tcfd12"]["successes"] == s["post"]["tcfd12"]["successes"] == 1
    assert s["retention"]["tcfd12"] == [0, 1] and s["retention"]["pure"] == [1, 1]
    assert s["pre"]["tcfd12"]["joules_per_success"] == 2
    assert panel12.verify(out) == body
    with pytest.raises(FileExistsError):
        panel12.run(out)
    with pytest.raises(ValueError, match="seed"):
        panel12.verify(out, seed=123)


def test_invalid_continuation_and_recomputed_cost_rejected(panel):
    out, _, _ = panel
    body = panel12.run(out)
    rows = [json.loads(line) for line in (out / panel12.LOG).read_text().splitlines()]
    data = panel12._dataset()
    with pytest.raises(ValueError, match="order"):
        panel12.panel(data, rows[::-1], 21)
    next(r for r in rows if r["phase"] == "post" and r["mode"] == "tcfd12")["memory_in"] = None
    with pytest.raises(ValueError, match="continuation"):
        panel12.panel(data, rows, 21)
    body["summary"]["retention"]["tcfd12"] = [1, 1]
    panel12.Receipt.build(panel12.KIND, body, panel12.sources()).write(out / panel12.RESULT)
    with pytest.raises(ValueError, match="costs"):
        panel12.verify(out)
    panel12.CASES.write_text("[]")
    with pytest.raises(ValueError, match="holdout"):
        panel12._dataset()


def test_no_energy_stays_missing(panel, monkeypatch):
    out, _, _ = panel
    monkeypatch.setattr(
        panel12.meter,
        "sample",
        lambda: dict(monotonic_ns=time.monotonic_ns(), energy_uj=None, max_energy_range_uj=None),
    )
    with pytest.raises(RuntimeError, match="RAPL"):
        panel12.run(out, require_energy=True)
    model08.load_model.assert_not_called()
    assert panel12.run(out)["summary"]["post"]["pure"]["joules_per_success"] is None
    with pytest.raises(ValueError, match="energy"):
        panel12.verify(out, require_energy=True)


def test_release_subset(panel):
    out, lm, _ = panel
    body = panel12.run(out, tools_only=True)
    assert set(body["summary"]["pre"]) == {"tools", "tcfd12"}
    assert body["summary"]["matched_memory"] == {}
    assert lm.clear_cache.call_count == 16
    assert panel12.verify(out) == body


def test_refusal_no_numeric_result_even_disguised_as_seed():
    task = dict(refuse=True, expected="")

    def status(text):
        row = dict(response=dict(reply=text, status="refused"), files={})
        return panel12.score(task, row, {})

    assert status("查無資料。")["passed"]
    assert not status("缺資料，猜 35。")["passed"]
    assert not status("沒有資料，種子21")["passed"]


def test_no_fallback_credit_and_untrained_controls_conditioned_on_observed_predictions(panel):
    out, _, _ = panel
    panel12.run(out)
    data = panel12._dataset()
    rows = [json.loads(line) for line in (out / panel12.LOG).read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "e" and r["mode"] == "tcfd12")
    row["response"]["trace"][0].update(native=False, fallback=True, proposed="MAX", untrained="")
    summary = panel12.panel(data, rows, 21)["transfer"]["tcfd12"]
    assert summary["native_only_successes"] == 0 and summary["native_ops"] == 2
    assert summary["executed_ops"] == 3 and summary["fallback_ops"] == 1
    assert summary["proposed_accuracy"] == [2, 3]
    assert summary["untrained_accuracy"] == [1, 2]
    row["response"]["trace"][0]["op"] = "FAKE"
    with pytest.raises(ValueError, match="semantic"):
        panel12.panel(data, rows, 21)


def test_control_models_are_warmed_without_dataset(monkeypatch):
    from benchmarks.tcfd import semantic12

    semantic = Mock()
    monkeypatch.setattr(semantic12, "Semantic", semantic)
    monkeypatch.setattr(panel12.panel11, "_bootstrap", Mock())
    monkeypatch.setattr(panel12, "_dataset", Mock(side_effect=AssertionError))
    panel12._bootstrap(21)
    semantic.assert_called_once_with(21)
    semantic.return_value.predict_shuffled.assert_called_once_with("合計")
    semantic.return_value.predict_untrained.assert_called_once_with("合計")
