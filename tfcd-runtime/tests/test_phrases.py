import itertools
import json

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.phrases import DIRECTIONS, Grammar, clause, parse

R = (1, 0)
U = (0, 1)
L = (-1, 0)


def test_independent_exhaustive_groundings():
    # Generate all possible labels and readout orders without the production pattern table.
    for length in (2, 3, 4):
        for observed in itertools.product((R, U), repeat=length):
            expected = set()
            for a, b in itertools.product(DIRECTIONS, repeat=2):
                for op in itertools.product(range(2), repeat=length):
                    if 0 in op and 1 in op and tuple((a, b)[j] for j in op) == observed:
                        expected.add((a, b, op))
            g = Grammar().learn("甲 合 乙", list(observed))
            assert {(v.nouns["甲"], v.nouns["乙"], v.ops["合"]) for v in g.models} == expected
            assert len(expected) == len(g.models)
            assert g.translate("甲 合 乙") == list(observed)
            assert (
                g.translate("乙 合 甲") is None
                or len({tuple((b, a)[j] for j in op) for a, b, op in expected}) == 1
            )


def test_conflicts_and_ambiguity_never_override_a_binding():
    g = Grammar().learn("甲 然後 乙", [R, U])
    assert g.translate("甲") is None
    assert g.translate("乙 然後 甲") == [U, R]
    assert g.ask() in ("甲 然後 甲", "乙 然後 乙")
    g = g.learn("甲 然後 丙", [R, L])
    assert g.translate("甲") == [R] and g.ask() is None
    with pytest.raises(ValueError):
        g.learn("丙 然後 乙", [U, L])
    assert g.translate("(丙 然後 甲) 然後 乙") == [L, R, U]
    h = g.learn("乙 夾 甲", [U, R, U])
    assert h.translate("丙 夾 (甲 然後 乙)") == [L, R, U, L]
    assert h.translate("(丙 夾 甲) 然後 乙") == [L, R, L, U]
    assert h.translate("(((甲 夾 甲) 夾 甲) 夾 甲) 夾 甲") is None
    assert h.translate("甲 夾 未見") is None
    with pytest.raises(ValueError):
        h.learn("乙 然後 甲", [U, U, R])
    with pytest.raises(ValueError):
        h.learn("乙 甲 乙", [U, U])
    with pytest.raises(ValueError):
        h.learn("乙 沿 丙", [U, R, L])
    with pytest.raises(ValueError):
        h.learn("乙 記 乙", [U, R])


def test_syntax_limits():
    for text in ("甲", "甲 乙 甲 乙", "甲 乙", "<script> 合 乙", "實體 合 乙", "甲 甲 乙"):
        with pytest.raises(ValueError):
            clause(text)
    for text in (
        "",
        "甲 乙",
        "(甲 乙 丙",
        "甲 乙 丙 乙 丁",
        ") 甲",
        "(" * 50 + "甲" + ")" * 50,
        "x" * 200,
    ):
        with pytest.raises(ValueError):
            parse(text)
    g = Grammar().learn("甲 一 甲", [R] * 4).learn("甲 二 甲", [R] * 4)
    with pytest.raises(ValueError, match="too many"):
        g.learn("甲 三 甲", [R] * 4)


def test_demo_is_one_transaction_and_survives_without_control(tmp_path):
    root = tmp_path / "store"
    initialize(root)
    with journal(root) as j:
        a = Lab(j, 207)
        a.train("track")
        v = a.apply({"action": "ask", "text": "如果 右 上"})["answer"]
        before = j.current
        with pytest.raises(ValueError):
            a.walk(v["trial"], "", "甲 合 甲")
        assert before == j.current and a.mind.pack() == before.data
        a.apply({"action": "walk", "trial": v["trial"], "label": "折角", "sentence": "甲 合 乙"})
        assert len(a.mind.grammar.models) == 2
        assert a.reply("新語 甲")["kind"] == "abstain"
        v = a.reply("如果 右 左")
        a.walk(v["trial"], "", "甲 合 丙")
        a.stroke([[20, 20], [40, 20], [40, 45]], "折角", j.current.digest)
        assert json.loads(j.current.data)["schema"] == 4
    with journal(root) as j:
        b = Lab(j, 207)
        assert b.mind.live is None and not b.mind.trial_budget
        assert b.mind.signs.entries["折角"] and b.mind.grammar.translate("丙") == [L]
        b.train("gear")
        v = b.reply("新語 (丙 合 乙) 合 甲")
        assert v["simulator_checked"] and len(v["keys"]) == 3
        assert "解釋" in b.reply("為什麼")["text"]
        assert b.walk(v["trial"], "")["kind"] == "walk"
        with pytest.raises(ValueError):
            b.walk(v["trial"], "")
        doc = json.loads(j.current.data)
        doc["sentences"][1][0] = "丙 合 丙"
        doc["clock"] += 1
        j.publish(
            doc["clock"],
            json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(),
        )
        with pytest.raises(ValueError):
            Mind.recover(j)
