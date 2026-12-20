"""Independent tiny fixtures, no real inference or access to the holdout."""

import hashlib
import json
import time
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.tcfd import model08, panel09


@pytest.fixture
def panel(tmp_path, monkeypatch):
    data = dict(
        docs={"doc.md": "tea"},
        files={"read.txt": "green"},
        web={"leaf": [dict(text="result")]},
        tasks=[
            dict(id="one", family="calc", prompt="a", expected="81", number=81),
            dict(id="two", family="read", prompt="b", expected="green"),
            dict(id="three", family="read", prompt="c", expected="ink", transfer="one"),
        ],
    )
    cases = tmp_path / "fixture.json"
    cases.write_text(json.dumps(data))
    monkeypatch.setattr(panel09, "CASES", cases)
    monkeypatch.setattr(panel09, "PIN", hashlib.sha256(cases.read_bytes()).hexdigest())
    monkeypatch.setattr(panel09, "sources", lambda: [("fixture.json", cases)])
    monkeypatch.setattr(panel09, "_bootstrap", lambda seed: None)
    monkeypatch.setattr(panel09.time, "sleep", lambda s: None)
    lm = SimpleNamespace(
        digest=panel09.weights08.SHA256,
        name="test model",
        clear_cache=Mock(),
        generate=Mock(return_value=("81", dict(input=5, output=2))),
    )
    monkeypatch.setattr(model08, "load_model", Mock(return_value=lm))

    def factory(model, root, arm, seed, search):
        assert seed == 21
        assert (root / "docs" / "doc.md").read_text() == "tea"
        assert (root / "files" / "read.txt").read_text() == "green"
        assert search("LEAF") == [dict(text="result")]
        assert search("absent") == []
        path = root / panel09.DATABASE

        def respond(text):
            assert text in ("a", "b", "c")
            assert path.exists() == (arm == "tcfd09" and text == "c")
            if arm == "pure":
                assert "green" in model.supplement and "expected" not in model.supplement
            else:
                assert not model.supplement
            if path.exists():
                assert path.read_bytes() == b"a"
                value = "ink"
            else:
                value = model.generate("system", [], text, 8)[0]
                if arm == "tools":
                    model.generate("system", [], text, 8)
                if arm in ("tcfd09", panel09.CONTROL):
                    path.write_bytes(text.encode())
            return dict(status="ok", reply=value, trace=[])

        return SimpleNamespace(respond=respond)

    monkeypatch.setattr(panel09, "_session", factory)
    ticks = count(1)
    zone = "intel-rapl:0/package-0"

    def sample():
        return dict(
            monotonic_ns=time.monotonic_ns(),
            energy_uj={zone: next(ticks) * 1_000_000},
            max_energy_range_uj={zone: 100_000_000},
        )

    monkeypatch.setattr(panel09.meter, "sample", sample)
    return tmp_path / "out", lm


def test_costs_include_failed_attempts_and_transfer_isolated(panel):
    out, lm = panel
    body = panel09.run(out, require_energy=True)
    assert lm.clear_cache.call_count == 13
    summary = body["summary"]
    for arm, stats in summary["cold"].items():
        assert stats["successes"] == 1 and stats["tasks"] == 2
        assert stats["package_joules"] == stats["joules_per_success"] == 2
        assert stats["measured"] == 2 and stats["numeric_mismatch"] == [0, 1]
        assert stats["calls"] == (4 if arm == "tools" else 2)
        assert stats["input_tokens"] == 5 * stats["calls"]
        assert stats["output_tokens"] == 2 * stats["calls"]
    saved, fresh = summary["transfer"]["tcfd09"], summary["transfer"][panel09.CONTROL]
    assert saved["calls"] == 0 and saved["no_calls"] == saved["successes"] == 1
    assert fresh["calls"] == 1 and fresh["successes"] == 0
    assert fresh["joules_per_success"] is None
    assert panel09.verify(out, 21) == body
    with pytest.raises(FileExistsError):
        panel09.run(out)
    with pytest.raises(ValueError, match="seed"):
        panel09.verify(out, 32)


def test_tamper_rejected(panel):
    out, _ = panel
    body = panel09.run(out)
    rows = [json.loads(line) for line in (out / panel09.LOG).read_text().splitlines()]
    data = panel09._dataset()
    with pytest.raises(ValueError, match="order"):
        panel09.panel(data, rows[::-1], 21)
    rows[0]["score"]["passed"] = False
    with pytest.raises(ValueError, match="score"):
        panel09.panel(data, rows, 21)
    body["summary"]["cold"]["pure"]["calls"] = 0
    panel09.Receipt.build(panel09.KIND, body, panel09.sources()).write(out / panel09.RESULT)
    with pytest.raises(ValueError, match="costs"):
        panel09.verify(out)
    panel09.CASES.write_text("[]")
    with pytest.raises(ValueError, match="holdout"):
        panel09._dataset()


def test_no_rapl_is_missing_and_strict_refuses(panel, monkeypatch):
    out, _ = panel
    monkeypatch.setattr(
        panel09.meter,
        "sample",
        lambda: dict(monotonic_ns=time.monotonic_ns(), energy_uj=None, max_energy_range_uj=None),
    )
    with pytest.raises(RuntimeError, match="RAPL"):
        panel09.run(out, require_energy=True)
    model08.load_model.assert_not_called()
    body = panel09.run(out)
    assert body["summary"]["cold"]["tcfd09"]["joules_per_success"] is None
    with pytest.raises(ValueError, match="energy"):
        panel09.verify(out, require_energy=True)


def test_failed_call_counted_and_no_fake_model(panel):
    out, lm = panel
    lm.generate.side_effect = ValueError
    proxy = panel09.Counted(lm)
    with pytest.raises(ValueError):
        proxy.generate("test", [], "test", 5)
    assert proxy.calls == [dict(input=0, output=0, completed=False)]
    model08.load_model.return_value = None
    with pytest.raises(ValueError, match="GGUF"):
        panel09.run(out)


def test_score_numeric_target_units_and_file_effects():
    def evaluate(task, text, files=None, status="ok"):
        row = dict(response=dict(reply=text, status=status), files=files or {})
        return panel09.score(task, row, {})

    num = dict(expected="33.10%", number=33.1)
    assert evaluate(num, "種子 21 為 ３３．１％")["passed"]
    assert evaluate(num, "133.10%")["numeric_mismatch"]
    assert not evaluate(num, "33.1")["passed"]
    assert not evaluate(num, "33.1")["numeric_mismatch"]
    assert not evaluate(num, "缺資料")["numeric_claim"]
    refuse = dict(expected="", refuse=True)
    assert evaluate(refuse, "沒有資料")["passed"]
    assert not evaluate(refuse, "沒有資料，猜 4 元")["passed"]
    write = dict(expected="梅花", save="one.md")
    assert evaluate(write, "已寫入梅花")["false_save"]
    assert not evaluate(write, "已寫入梅花", {"one.md": "桃花"})["passed"]
    assert evaluate(write, "已寫入梅花", {"one.md": "梅花"})["passed"]
    assert not evaluate(write, "梅花", {"one.md": "梅花", "two.md": "額外"})["passed"]


def test_reject_unpaired_transfer_and_unsafe_fixture_names():
    with pytest.raises(ValueError, match="transfer"):
        list(panel09.order([dict(id="a", transfer="b")]))
    with pytest.raises(ValueError, match="fixture"):
        panel09._leaf("../outside")


def test_tools_only_recheck_records_arms(panel):
    out, lm = panel
    body = panel09.run(out, tools_only=True)
    assert set(body["summary"]["cold"]) == {"tools", "tcfd09"}
    assert set(body["summary"]["transfer"]) == {"tools", "tcfd09", "tcfd09_cold"}
    assert lm.clear_cache.call_count == 7
    assert panel09.verify(out) == body
