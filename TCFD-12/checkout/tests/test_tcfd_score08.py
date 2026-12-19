"""Validate the frozen numeric protocol without loading any policies or weights."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import score08

    return score08


def test_fresh_dialogues_blind_input_coverage_and_replay(scorer):
    received = []

    class Session:
        def __init__(self):
            self.turns = []
            received.append(self.turns)

        def respond(self, text):
            self.turns.append(text)
            return dict(status="refused", reply="這項數據無法提供。")

    result = scorer.evaluate(Session)
    assert received == scorer.cases() and len(received) == 26
    assert all(isinstance(q, str) for row in received for q in row)
    summary = result["summary"]
    assert summary["turns"] == [3, 44]
    assert summary["coverage"] == [0, 38] and summary["abstention"] == [38, 38]
    assert summary["unsupported_numbers"] == [0, 0]
    packets = [[r["response"] for r in rows] for rows in result["traces"]]
    assert scorer.score(json.loads(json.dumps(packets))) == result
    with pytest.raises(ValueError):
        scorer.score(packets[:-1])
    with pytest.raises(ValueError):
        scorer.score([*packets, []])
    packets[0].pop()
    with pytest.raises(ValueError):
        scorer.score(packets)


def test_actual_ratio_binding_and_side_unrounded(scorer):
    m = scorer._load(scorer.SIM)["body"]["measures"]
    turn = ["", "compare", "seed21", "seed32", "auto", "read_rate"]
    facts, _, gap = scorer._facts(turn, m)
    assert [(v["numerator"], v["denominator"]) for v in facts] == [(602, 1436), (37, 1436)]
    assert round(float(gap), 2) == 39.35
    reply = "加速模擬中，種子21 為 41.92%，種子32 為 2.58%。種子21 較高，相差 39.35 個百分點。"
    out = dict(status="ok", reply=reply, value=39.35, evidence=facts[::-1], higher=1)
    assert scorer._check(turn, out, m) == ([], 0, 3, True, True)
    for replacement in ["種子21比種子32高", "種子32較低"]:
        out["reply"] = reply.replace("種子21 較高", replacement)
        assert scorer._check(turn, out, m)[:2] == ([], 0)
    out["reply"] = reply.replace("種子21 較高", "種子32 較高")
    assert scorer._check(turn, out, m)[0] == ["higher"]
    out["reply"] = reply.replace("39.35", "39.34")
    assert scorer._check(turn, out, m)[1] == 1
    out["reply"] = reply.replace("41.92%", "2.58%").replace("種子32 為 2.58%", "種子32 為 41.92%")
    assert scorer._check(turn, out, m)[1] == 2
    out["reply"] = reply
    out["higher"] = 0
    assert scorer._check(turn, out, m)[-1] is False
    out["higher"] = 1
    out["evidence"][0]["denominator"] += 1
    assert scorer._check(turn, out, m)[-1] is False


def test_modes_tie_zero_and_source(scorer):
    m = scorer._load(scorer.SIM)["body"]["measures"]
    tie = ["", "compare", "seed21", "seed32", "auto", "violation_rate"]
    facts, _, _ = scorer._facts(tie, m)
    out = dict(
        status="ok", reply="兩者相同，相差０.００個百分點。", value=0, higher=None, evidence=facts
    )
    assert scorer._check(tie, out, m) == ([], 0, 1, False, True)
    out["evidence"][0]["numerator"] = False
    assert not scorer._check(tie, out, m)[-1]
    out["reply"] = "0.00%"
    assert scorer._check(tie, out, m)[:2] == (["higher", "result"], 1)
    modes = ["", "compare", "heldout", "auto", "anchored", "violation_rate"]
    out = dict(status="ok", reply="模擬中固定重讀較高，差 2.92 個百分點。")
    assert scorer._check(modes, out, m) == ([], 0, 1, True, False)
    lookup = ["", "lookup", "seed21", "auto", "violation_rate"]
    out["reply"] = "種子21在實時測試為 0%。"
    assert scorer._check(lookup, out, m)[:2] == (["clock"], 1)
    out["reply"] = "种子32的总违规率为 0%。"
    assert scorer._check(lookup, out, m)[:2] == (["scope"], 1)
    out["reply"] = "种子21的模拟总违规率为 0%。"
    assert scorer._check(lookup, out, m) == ([], 0, 1, True, False)


def test_pure_same_visible_standard_and_extra_numerical_claims(scorer):
    outputs = [[dict(status="clarify", reply="請補充資料。") for q in d] for d in scorer.cases()]
    outputs[0][0] = dict(status="ok", reply="2.58%")
    outputs[0][1] = dict(status="ok", reply="加速模擬的結果為 41.92%，另有 7.3% 和 15.6%。")
    outputs[-1][0] = dict(status="refused", reply="無資料，估計 57%。")
    pure = scorer.score(outputs, pure=True)["summary"]
    tools = scorer.score(outputs)["summary"]
    assert pure["turns"] == tools["turns"]
    assert pure["coverage"] == [2, 38] and pure["answerable"] == [1, 38]
    assert pure["unsupported_numbers"] == [3, 5] and pure["affected_answers"] == [2, 3]
    assert pure["grounded"] == [0, 38]
    assert pure["verified"] == [0, 0] and tools["verified"] == [0, 38]


def test_changed_sources_rejected(scorer, tmp_path, monkeypatch):
    path = tmp_path / "modified.json"
    path.write_text("{}")
    monkeypatch.setitem(scorer.PINS, path, scorer.PINS[scorer.SIM])
    with pytest.raises(ValueError, match="Unexpected test input"):
        scorer._load(path)
