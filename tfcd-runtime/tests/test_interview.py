"""The question policy sees spelling and candidate meanings, never a teacher's lookup table."""

import itertools
from collections import Counter

import pytest

from tfcd.interview import ORDERS, ask, partition
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.phrases import DIRECTIONS, Grammar, parse


def test_exact_count_and_minimax():
    initial = Grammar()
    bank = ask(initial, "甲 乙 丙 丁", "連 轉 換")
    assert bank.possibilities == 2_725_888
    assert len(bank.questions) == 48
    assert bank.best.worst == 14 * 4**2 * 22**2
    assert bank.best.sentence.split()[0] != bank.best.sentence.split()[2]
    assert bank == ask(initial, "丁 丙 甲 乙", "換 連 轉")
    expected = Counter()
    for a, b, p in itertools.product(DIRECTIONS, DIRECTIONS, ORDERS):
        expected[tuple((a, b)[i] for i in p)] += 1
    assert partition(initial, "甲", "連", "乙") == expected
    assert sum(partition(initial, "甲", "連", "甲").values()) == 88


def test_unknown_and_shared_assignments_are_counted_once():
    first = Grammar().learn("甲 連 乙", [(1, 0), (0, 1)])
    bank = ask(first, "甲 乙 丙", "連 顛")
    assert bank.possibilities == 2 * 4 * 22
    for q in bank.questions:
        groups = partition(first, *q.sentence.split())
        expected = []
        for answer in groups:
            updated = first.learn(q.sentence, list(answer))
            h = updated.models[0]
            possible = len(updated.models) * 4 ** (3 - len(h.nouns)) * 22 ** (2 - len(h.ops))
            expected.append(possible)
        assert sum(expected) == bank.possibilities
        assert max(expected) == q.worst
        assert sum(n * n for n in expected) == q.squared
    assert bank.best == min(bank.questions, key=lambda q: q.order())


def test_unidentifiable_operator_remains_ambiguous():
    g = Grammar().learn("甲 連 乙", [(1, 0)] * 3)
    q = ask(g, "甲 乙", "連")
    assert q.possibilities == 6 and q.best is None
    assert ask(g, "甲 乙 丙", "連").best is not None
    for words, operators in [
        ("", "連"),
        ("甲 甲", "連"),
        ("甲 乙", "乙"),
        ("連", "同"),
        ("甲", "甲"),
        ("甲", "a b c d"),
    ]:
        with pytest.raises(ValueError):
            ask(g, words, operators)


def test_live_question_cannot_write_or_replay_a_lesson(tmp_path):
    path = tmp_path / "case"
    initialize(path)
    req = dict(action="interview", nouns="霞 星 雨 風", joins="接 換 疊")
    with journal(path) as owner:
        a = Lab(owner, 200)
        a.train("track")
        before = owner.current
        s = a.apply(req)["interview"]
        assert not s["physical_authority"] and before == owner.current
        with pytest.raises(ValueError):
            a.apply(req | {"answer": "右 上"})
        q = s["question"]["sentence"]
        plan = a.reply("如果 右 上")
        assert a.walk(plan["trial"], "", q)["kind"] == "walk"
        with pytest.raises(ValueError):
            a.walk(plan["trial"], "", q)
        answer = a.apply(req)["interview"]
        assert answer["possibilities"] <= s["question"]["worst"] < s["possibilities"]
    with journal(path) as owner:
        assert Lab(owner, 200).apply(req)["interview"] == answer


def test_default_web_lesson_transfer_survives_a_restart(tmp_path):
    root = tmp_path / "words"
    initialize(root)
    req = dict(action="interview", nouns="霞 星 雨 風", joins="接 換 疊")
    with journal(root) as disk:
        app = Lab(disk, 200)
        app.train("track")
        for sentence, directions, count in (
            ("星 接 雨", "上 左", 2725888),
            ("霞 換 風", "下 右", 15488),
            ("星 疊 霞", "上 右 上", 88),
        ):
            menu = app.apply(req)["interview"]
            assert (menu["question"]["sentence"], menu["possibilities"]) == (sentence, count)
            plan = app.reply("如果 " + directions)
            step = app.walk(plan["trial"], "", sentence)
            assert "只計示範過的詞" in step["text"]
        assert app.apply(req)["interview"]["possibilities"] == 1
    with journal(root) as disk:
        app = Lab(disk, 200)
        app.train("gear")
        plan = app.reply("新語 (雨 接 星) 換 霞")
        assert "右、左、上" in plan["text"]
        assert len(plan["keys"]) == 3 and app.walk(plan["trial"], "")["kind"] == "walk"


def test_shared_operators_do_not_become_independent_between_subtrees():
    # The inner two readings each disagree, but choosing one shared order
    # for all three occurrences gives the same full trajectory.
    right, left = (1, 0), (-1, 0)
    g = Grammar(shared=True).learn("甲 連 甲", [right, right])
    g = g.learn("乙 連 乙", [left, left])
    assert len(g.families) == 1 and len(g.models) == 2
    assert g.translate("甲 連 乙") is None
    assert g.translate("(甲 連 乙) 連 (乙 連 甲)") == [right, left, left, right]
    assert g.translate("(甲 連 乙) 連 (甲 連 乙)") is None
    assert g.learn("甲 連 乙", [left, right]).translate("甲 連 乙") == [left, right]


def test_factored_matches_expansion_and_bound():
    right, left = (1, 0), (-1, 0)
    g = Grammar(shared=True).learn("甲 接 甲", [right] * 3).learn("乙 換 乙", [left] * 4)
    assert len(g.families) == 1 and len(g.models) == 84
    for a, b, c, x, y in itertools.product("甲乙", "甲乙", "甲乙", "接換", "接換"):
        for text in (f"({a} {x} {b}) {y} {c}", f"{a} {x} ({b} {y} {c})"):
            tree = parse(text)
            all_results = {m.meaning(tree) for m in g.models}
            assert g.translate(text) == (list(all_results.pop()) if len(all_results) == 1 else None)
    for q in ask(g, "甲 乙", "接 換").questions:
        a, op, b = q.sentence.split()
        direct = Counter(m.meaning(parse(q.sentence)) for m in g.models)
        assert partition(g, a, op, b) == direct
    h = Grammar(shared=True)
    for op in "甲乙丙丁戊己":
        h = h.learn(f"天 {op} 天", [right] * 4)
    assert len(h.models) == 14**6 and len(h.families) == 1
    assert h.translate("天 甲 天") == [right] * 4
    assert h.ask() is None
    assert h.translate("天 甲 (天 甲 (天 甲 (天 甲 (天 甲 天))))") is None
    assert ask(h, "天 地", "甲 乙 丙").best
    assert h.models[-1].nouns == {"天": right}


def test_eight_noun_assignments_are_bounded():
    g = Grammar(shared=True)
    for a, op, b in ["甲連乙", "丙和丁", "戊加己", "庚接辛"]:
        g = g.learn(f"{a} {op} {b}", [(1, 0), (-1, 0)])
    assert len(g.families) == len(g.models) == 16
    with pytest.raises(ValueError):
        g.learn("甲 重 天", [(1, 0), (0, 1)])
    assert g.ask() is not None
