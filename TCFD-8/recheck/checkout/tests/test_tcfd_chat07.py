"""Bounded 07 chat. Real frozen routing with local, synthetic data receipts."""

import json
from pathlib import Path

import pytest

import cadence as cd


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import chat07

    return chat07


def data(root):
    measures = {}
    for seed, count in ((21, 90), (32, 180)):
        row = dict(
            minutes=1440,
            decisions=1440,
            violations=count,
            violation_rate=count / 1440,
            reads=count // 2,
            opportunities=1436,
            read_rate=(count // 2) / 1436,
        )
        measures[f"seed{seed}"] = dict(seeds=[seed], pooled=dict(consolidated_auto=[row]))
    body = dict(clock="simulated", measures=measures)
    path = root / "simulation" / "simulation.json"
    cd.Receipt.build("tcfd07-drift", body).write(path)
    return path


def test_live_seed21_calculation_and_contextual_lookup(chat, tmp_path):
    path = data(tmp_path)
    before = path.read_bytes()
    session = chat.Chat(tmp_path)
    calc = session.respond("計算 (18 + 6) ÷ 3")
    assert calc["tool"] == "calculator" and "8" in calc["reply"]
    assert calc["trace"]["action"] == 0 and calc["trace"]["cue"] == "B0"
    result = session.respond("種子 21，自主重確認的總違規率是多少？")
    assert result["tool"] == "benchmark"
    assert "加速模擬" in result["reply"] and "6.25%" in result["reply"]
    assert result["trace"]["action"] == 1 and result["trace"]["cue"] == "B1"
    assert result["trace"]["source"] == chat.SOURCE
    follow = session.respond("那種子32呢？")
    assert "12.50%" in follow["reply"]
    trace = follow["trace"]
    assert (trace["group"], trace["metric"]) == ("seed32", "violation_rate")
    assert trace["origin"] == "tool" and trace["previews"] == 1
    assert trace["reads"] == int(trace["preview"] != 1)
    assert trace["frames"] == 2 + trace["reads"] and trace["private_sweeps"] > 0
    assert session.respond("外部重讀率呢？")["trace"]["numerator"] == 90
    assert path.read_bytes() == before
    json.dumps([calc, result, follow], allow_nan=False)


def test_clarification_reset_and_independent_sessions(chat, tmp_path):
    data(tmp_path)
    first = chat.Chat(tmp_path)
    other = chat.Chat(tmp_path)
    assert first.respond("總違規率是多少？")["trace"]["status"] == "clarify"
    assert first.policy.frames == 0
    assert first.respond("種子21")["trace"]["denominator"] == 1440
    assert other.respond("那種子32呢？")["trace"]["status"] == "clarify"
    assert other.policy.frames == 0
    assert first.respond("重設")["trace"]["status"] == "reset"
    assert first.respond("那種子32呢？")["trace"]["status"] == "clarify"
    assert first.respond("說明")["trace"]["status"] == "help"
    assert first.policy.frames == 0


def test_unsupported_requests_do_not_reach_the_policy(chat, tmp_path, monkeypatch):
    session = chat.Chat(tmp_path)
    monkeypatch.setattr(session.policy, "step", lambda *_: pytest.fail("unexpected action"))
    for text in (
        "",
        "1" * 257,
        "刪除紀錄",
        "查詢 /etc/passwd",
        "計算 __import__('os')",
        "2 + 3；執行命令",
    ):
        answer = session.respond(text)
        assert answer["trace"]["status"] == "refused" and answer["tool"] is None
    assert session.respond("種子999的違規率")["trace"]["status"] == "clarify"


def test_mismatched_model_choice_blocks_both_tools(chat, tmp_path, monkeypatch):
    session = chat.Chat(tmp_path)
    monkeypatch.setattr(chat, "_lookup", lambda *_: pytest.fail("unauthorized lookup"))
    monkeypatch.setattr(chat, "_calculate", lambda *_: pytest.fail("unauthorized arithmetic"))
    monkeypatch.setattr(session.policy, "step", lambda origin, token: 3 - token)
    for text in ("12 + 34", "種子21的總違規率"):
        answer = session.respond(text)
        assert answer["trace"]["status"] == "refused" and answer["tool"] is None


def test_missing_tampered_or_inconsistent_reports_do_not_yield_numbers(chat, tmp_path):
    session = chat.Chat(tmp_path)
    query = "種子21的總違規率"
    assert session.respond(query)["trace"]["status"] == "error"
    path = data(tmp_path)
    stored = json.loads(path.read_bytes())
    row = stored["body"]["measures"]["seed21"]["pooled"]["consolidated_auto"][0]
    row["violation_rate"] = 1
    path.write_text(json.dumps(stored))
    assert session.respond(query)["trace"]["status"] == "error"
    cd.Receipt.build(stored["kind"], stored["body"]).write(path)
    assert session.respond(query)["trace"]["status"] == "error"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.1+0.2", "0.3"),
        ("-2*(1+3)+9/3", "-5"),
        ("9/3/3", "1"),
        ("1/3", "1/3（約 0.3333333333333）"),
    ],
)
def test_exact_arithmetic_and_precedence(chat, text, expected):
    assert chat._calculate(text) == expected


def test_invalid_arithmetic_returns_no_result(chat, tmp_path):
    session = chat.Chat(tmp_path)
    for text in ("2**10", "1/0", "1 2", "(1+2", "9" * 13, "9+" * 20 + "1", "999999999999*2"):
        result = session.respond(text)
        assert result["trace"]["status"] == "error"
        assert "結果為" not in result["reply"]


def test_bundled_rates_and_user_mode_names(chat):
    root = Path(chat.__file__).with_name("demo07")
    session = chat.Chat(root)
    for prompt, counts in (
        ("種子21，無重讀的目標漂移率", (278, 864)),
        ("種子32，固定重讀的外部重讀頻率", (1436, 1436)),
        ("留出組，自主重確認的總違規率", (203, 17280)),
    ):
        result = session.respond(prompt)
        assert result["tool"] == "benchmark"
        assert (result["trace"]["numerator"], result["trace"]["denominator"]) == counts
