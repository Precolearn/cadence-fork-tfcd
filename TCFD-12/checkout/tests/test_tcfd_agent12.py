import json
from fractions import Fraction
from pathlib import Path

import pytest

from benchmarks.tcfd.agent12 import DEMO, Agent12, clauses
from benchmarks.tcfd.serve12 import DEMOS, make_server


class Model:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.prompts = []

    def generate(self, _system, _history, text, _limit, *, line):
        self.prompts.append(text)
        return next(self.answers), dict(input=8, output=2, truncated=False)


def create(model, path, **options):
    app = Agent12(model, path, **options)
    Path(path, "docs", "example.md").write_text(DEMO)
    return app


@pytest.mark.parametrize(("i", "expected"), [(0, 120), (1, 20), (2, 144), (3, 95)])
def test_native_semantic_no_model(i, expected, tmp_path):
    model = Model()
    app = create(model, tmp_path)
    result = app.respond(DEMOS[i][1])
    assert result["status"] == "ok" and result["value"] == expected
    assert not model.prompts and result["usage"]["attempts"] == 0
    ops = [t for t in result["trace"] if t["tool"] == "semantic"]
    assert all(t["native"] and not t["fallback"] for t in ops)
    assert len(ops) == (1 if not i else 2)
    assert result["sources"] == ["docs/example.md"]


def test_tools_get_masked_input_and_same_output(tmp_path):
    model = Model("ADD", "DIV")
    app = create(model, tmp_path, mode="tools")
    result = app.respond(DEMOS[1][1])
    assert result["value"] == 20 and result["usage"]["calls"] == 2
    assert all("晨班" not in p and "84" not in p for p in model.prompts)
    assert all(not s["native"] for s in result["trace"] if s["tool"] == "semantic")


def test_no_model_authority(tmp_path):
    model = Model("ADD", "寫入 hidden.txt")
    a = create(model, tmp_path, mode="tools")
    r = a.respond(DEMOS[1][1])
    assert r["status"] == "clarify" and not a.tools.listing() and r["value"] is None


def test_low_confidence_requests_fallback_and_respects_cap(tmp_path, monkeypatch):
    model = Model("SUB")
    a = create(model, tmp_path, max_calls=1)
    monkeypatch.setattr(a.semantic, "raw", lambda _x: ("MUL", 0.0))
    r = a.respond(DEMOS[2][1])
    assert r["status"] == "clarify" and r["usage"]["attempts"] == 1
    stage = next(s for s in r["trace"] if s["tool"] == "semantic")
    assert stage["op"] == "SUB" and stage["proposed"] == "MUL" and stage["fallback"]


def test_rejected_write_never_becomes_a_lookup(tmp_path):
    a = create(Model(), tmp_path)
    r = a.respond("將「晨班入場」和「午後入場」相加，等待同意再存為 out.txt")
    assert r["status"] != "ok" and not a.tools.listing()
    assert not any(s["tool"] in ("semantic", "write") for s in r["trace"])


def test_missing_ambiguous_and_changed_data(tmp_path, monkeypatch):
    a = create(Model(), tmp_path)
    assert a.respond("把「未知」與「晨班入場」相加")["status"] == "clarify"
    f = tmp_path / "docs" / "other.md"
    f.write_text("午後入場 35 人。")
    assert a.respond(DEMOS[0][1])["status"] == "clarify"
    f.write_text("無關內容。")
    fn = a._operation

    def change(s):
        (tmp_path / "docs" / "example.md").write_text(DEMO.replace("84", "85"))
        return fn(s)

    monkeypatch.setattr(a, "_operation", change)
    r = a.respond(DEMOS[0][1])
    assert r["status"] == "clarify" and r["value"] is None and not a.last_verified


@pytest.mark.parametrize(
    ("op", "expected"), [("MIN", 4), ("MAX", 12), ("ADD", 16), ("SUB", 8), ("MUL", 48), ("DIV", 3)]
)
def test_executor_parameterized(tmp_path, op, expected):
    a = create(Model(), tmp_path)
    a.respond("重設")
    value, _ = a._execute_relation(Fraction(12), Fraction(4), {"op": op, "native": True})
    assert value == expected


def test_no_task_names_in_features():
    first = clauses("從「甲隊」減去「乙隊」；再乘以 9")
    second = clauses("從「客戶A」減去「客戶B」；再乘以 7")
    assert [s.masked for s in first] == [s.masked for s in second]
    assert first[0].inputs != second[0].inputs
    assert not clauses("查文件「甲隊」")
    assert not clauses("把「甲」和「乙」相加，存成 file.md")


def test_local_chat(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "demo.md").write_text(DEMO)
    with make_server(port=0, root=tmp_path) as server:
        assert b"TCFD 12" in server.page
        assert json.loads(server.info)["max_calls"] == 3
        status, payload = server.turn({"text": DEMOS[1][1]})
        assert status == 200
        public = json.loads(payload)
        assert "20" in public["reply"] and not public["usage"]["calls"]
        assert all("shuffled" not in step for step in public["trace"])
