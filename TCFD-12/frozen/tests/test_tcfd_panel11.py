"""Synthetic panel exercising arm isolation, retention and real-meter handling."""

import hashlib
import json
import time
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.tcfd import model08, panel11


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
    monkeypatch.setattr(panel11, "CASES", cases)
    monkeypatch.setattr(panel11, "PIN", hashlib.sha256(cases.read_bytes()).hexdigest())
    monkeypatch.setattr(panel11, "sources", lambda: [("tests.json", cases)])
    monkeypatch.setattr(panel11, "_bootstrap", lambda seed: None)
    monkeypatch.setattr(panel11.time, "sleep", lambda s: None)
    lm = SimpleNamespace(
        name="test",
        digest=panel11.weights08.SHA256,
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
            if arm in panel11.DATABASES:
                path = root / panel11.DATABASES[arm]
                pre = path.read_text() if path.is_file() else ""
                # The host copy must derive from full 11, never 09 or 10.
                if arm == panel11.HOST:
                    assert pre == "tcfd11cd"
                path.write_text((pre or arm) + text)
            events.append((arm, text, pre))
            if pre:
                reply = "81" if text != "a" else "0"
            else:
                reply = model.generate("demo", [], text, 120)[0] if text != "b" else "0"
                if text == "b":
                    model.generate("demo", [], text, 120)
            trace = []
            if arm in ("tcfd11", panel11.HOST, panel11.EMPTY):
                reuse = text in ("e", "f") and bool(pre)
                trace.append(
                    dict(
                        tool="compose",
                        composed=reuse,
                        hit=reuse,
                        risk=False,
                        router=reuse and arm == "tcfd11",
                        known=reuse,
                        exact=False,
                        fragments=["quote", "sum"],
                        signature="combo" if text == "e" else text if text != "f" else "c",
                    )
                )
            return dict(reply=reply, status="ok", trace=trace)

        return SimpleNamespace(respond=respond)

    monkeypatch.setattr(panel11, "_session", factory)
    ticks = count(1)
    zone = "intel-rapl:0/package-0"

    def sample():
        return dict(
            monotonic_ns=time.monotonic_ns(),
            energy_uj={zone: next(ticks) * 1000000},
            max_energy_range_uj={zone: 200000000},
        )

    monkeypatch.setattr(panel11.meter, "sample", sample)
    return tmp_path / "out", lm, events


def test_fresh_files_continuing_state_isolated_old_probes_and_denominators(panel):
    out, lm, events = panel
    body = panel11.run(out, require_energy=True)
    assert lm.clear_cache.call_count == 52
    assert len([x for x in lm.generate.call_args_list if x.args[3] == 72]) == 8
    for arm in ("tcfd09", "tcfd10", "tcfd11"):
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
    assert all(
        not pre for arm, _, pre in events if arm not in ("tcfd09", "tcfd10", "tcfd11", panel11.HOST)
    )
    s = body["summary"]
    assert s["transfer"][panel11.EMPTY]["calls"] == 2
    assert s["transfer"]["tcfd10"]["calls"] == 0
    assert s["cold"]["tcfd10"]["calls"] == 1
    full = s["transfer"]["tcfd11"]
    host = s["transfer"][panel11.HOST]
    assert full["router_rate"] == 1 and host["router"] == 0
    for arm in (full, host):
        assert arm["composed"] == arm["composed_zero_call_successes"] == 2
        assert arm["novel_composed_successes"] == arm["novel_composed_zero_call_successes"] == 1
        assert arm["hit_rate"] == 1 and arm["known_rate"] == 1
    assert s["transfer"][panel11.EMPTY]["novel_composed_successes"] == 0
    assert s["pre"]["tcfd10"]["successes"] == s["post"]["tcfd10"]["successes"] == 1
    assert s["retention"]["tcfd10"] == [0, 1] and s["retention"]["pure"] == [1, 1]
    assert s["pre"]["tcfd10"]["joules_per_success"] == 2
    assert panel11.verify(out) == body
    with pytest.raises(FileExistsError):
        panel11.run(out)
    with pytest.raises(ValueError, match="seed"):
        panel11.verify(out, seed=123)


def test_invalid_continuation_and_recomputed_cost_rejected(panel):
    out, _, _ = panel
    body = panel11.run(out)
    rows = [json.loads(line) for line in (out / panel11.LOG).read_text().splitlines()]
    data = panel11._dataset()
    with pytest.raises(ValueError, match="order"):
        panel11.panel(data, rows[::-1], 21)
    next(r for r in rows if r["phase"] == "post" and r["mode"] == "tcfd10")["memory_in"] = None
    with pytest.raises(ValueError, match="continuation"):
        panel11.panel(data, rows, 21)
    body["summary"]["retention"]["tcfd10"] = [1, 1]
    panel11.Receipt.build(panel11.KIND, body, panel11.sources()).write(out / panel11.RESULT)
    with pytest.raises(ValueError, match="costs"):
        panel11.verify(out)
    panel11.CASES.write_text("[]")
    with pytest.raises(ValueError, match="holdout"):
        panel11._dataset()


def test_no_energy_stays_missing(panel, monkeypatch):
    out, _, _ = panel
    monkeypatch.setattr(
        panel11.meter,
        "sample",
        lambda: dict(monotonic_ns=time.monotonic_ns(), energy_uj=None, max_energy_range_uj=None),
    )
    with pytest.raises(RuntimeError, match="RAPL"):
        panel11.run(out, require_energy=True)
    model08.load_model.assert_not_called()
    assert panel11.run(out)["summary"]["post"]["pure"]["joules_per_success"] is None
    with pytest.raises(ValueError, match="energy"):
        panel11.verify(out, require_energy=True)


def test_final_scalar_checked_in_both_reply_and_actual_file():
    def grade(reply, content):
        question = dict(expected="78", number=78, save="note3.md")
        row = dict(files={"note3.md": content}, response=dict(reply=reply, status="ok"))
        return panel11.score(question, row, {})

    assert grade("總額為 78 元，已新增 note3.md", "39 × 2 = 78 元。依據 docs/test2.txt 第 5 行")[
        "passed"
    ]
    bad = grade("單價 78 元，總額 234 元", "單價 78 元，總額 234 元")
    assert bad["numeric_mismatch"] and not bad["passed"]
    assert "missing_or_wrong_file" in bad["reasons"] and "result" in bad["reasons"]
    assert not grade("78 元", "78 元共 234 元")["passed"]
    assert not grade("78%", "78")["passed"]


def test_paired_release_subset(panel):
    out, lm, _ = panel
    body = panel11.run(out, tools_only=True)
    assert set(body["summary"]["pre"]) == {"tools", "tcfd11"}
    assert set(body["summary"]["transfer"]) == {"tools", "tcfd11", panel11.EMPTY, panel11.HOST}
    assert lm.clear_cache.call_count == 20
    assert panel11.verify(out) == body


def test_choice_must_indicate_winner_and_final_number():
    task = dict(number=102, expected="102", winner="青茶")

    def grade(reply):
        return panel11.score(task, dict(files={}, response=dict(reply=reply, status="ok")), {})

    assert grade("紅茶 120 元。青茶較便宜，共 102 元。")["passed"]
    assert grade("較便宜的是「青茶」，總價 102 元")["passed"]
    assert not grade("青茶 105 元，紅茶較便宜，共 102 元。")["passed"]
    assert not grade("青茶較便宜，共 102 元。最後要付 120 元。")["passed"]


def test_novel_composition_needs_known_combined_procedure_and_new_signature():
    e = dict(signature="a", fragments=["b", "c"], hit=True, known=True, composed=True, exact=False)
    assert panel11._novel(e, set())
    assert not panel11._novel(e, {"a"})
    for k in ("hit", "known", "composed", "exact"):
        assert not panel11._novel(dict(e, **{k: not e[k]}), set())
    assert not panel11._novel(dict(e, fragments=["b", "b"]), set())
