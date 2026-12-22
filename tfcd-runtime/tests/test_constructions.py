from itertools import product

import pytest

from tfcd.ask_phrase import questions
from tfcd.constructions import (
    Rule,
    Syntax,
    chart,
    expand,
    hypotheses,
    solve_missing,
    spans,
)


def examples(*items):
    return [(tuple(q), tuple(a)) for q, a in items]


BASIC = examples(("碧波", "R"), ("流星", "U"), ("飛魚", "LU"), ("回家", "L"))
ORDER = BASIC + examples(
    ("碧波接流星", "RU"), ("回家接碧波", "LR"), ("碧波兩次", "RR"), ("飛魚兩次", "LULU")
)
SCOPE = examples(("碧波接回家兩次", "RLL"), ("流星接飛魚兩次", "ULULU"))


def test_unsegmented_transfer_without_implicit_commands():
    a = Syntax(ORDER)
    assert a.interpret(tuple("流星接飛魚")).output == tuple("ULU")
    assert a.interpret(tuple("流星接飛魚")).status == "derived"
    assert a.interpret(tuple("回家兩次兩次")).output == tuple("LLLL")
    assert a.interpret(tuple("碧波")).status == "seen"
    assert a.interpret(tuple("流星然後飛魚")).status == "unknown"
    assert a.interpret(tuple("兩次")).status == "unknown"
    assert a.interpret(tuple("流星接回家兩次")).status == "ambiguous"
    assert set(a.interpret(tuple("流星接回家兩次")).options) == {tuple("ULL"), tuple("ULUL")}
    b = Syntax(ORDER + SCOPE)
    guess = b.interpret(tuple("流星接回家兩次"))
    assert guess.output == tuple("ULL")
    assert guess.trees[0].indices == (0, 1, 1)
    assert b.interpret(tuple("流星接回家兩次"), precedence=False).status == "ambiguous"


def test_scope_can_be_taught_in_opposite_direction_and_revoked():
    rev = examples(("碧波接回家兩次", "RLRL"), ("流星接飛魚兩次", "ULUULU"))
    a = Syntax(ORDER + rev)
    query = tuple("流星接回家兩次")
    assert a.interpret(query).output == tuple("ULUL")
    b = Syntax(ORDER + rev + examples(("回家接飛魚兩次", "LLULU")))
    assert not b.interpret(query).output
    assert Syntax(ORDER + SCOPE).interpret(query).output == tuple("ULL")
    c = Syntax(ORDER + SCOPE + rev)
    assert c.interpret(query).status == "conflict"
    assert c.interpret(tuple("碧波")).status == "conflict"
    assert not questions(c, [query])


def test_reversal_and_unknown_word():
    rev = BASIC + examples(("碧波接流星", "UR"), ("回家接碧波", "RL"))
    a = Syntax(rev)
    assert a.interpret(tuple("流星接飛魚")).output == tuple("LUU")
    assert not a.interpret(tuple("飛魚接回頭")).output
    assert not Syntax(rev[:-1]).interpret(tuple("流星接飛魚")).output
    assert not Syntax(rev * 2 + examples(("飛魚接流星", "LUU"))).interpret(tuple("流星接飛魚")).output
    assert not Syntax([*rev[:-1], rev[-2]]).interpret(tuple("流星接飛魚")).output


def test_ask_for_a_decisive_binding_before_a_repeat():
    lessons = BASIC + examples(("碧波接碧波", "RR"), ("流星接流星", "UU"))
    s = Syntax(lessons)
    pool = list(map(tuple, ["流星接流星", "回家接回家", "碧波接飛魚", "碧波接流星"]))
    assert questions(s, pool) == (pool[2],)
    assert s.interpret(pool[2]).status == "ambiguous"
    assert set(s.interpret(pool[2]).options) == {tuple("RLU"), tuple("LUR")}
    assert Syntax(lessons + examples(("碧波接飛魚", "RLU"))).interpret(pool[3]).output == tuple("RU")
    assert len(questions(s, pool, 3)) == 3
    assert len(questions(s, pool, 4)) == 3


def test_overlap_repetition_search_bound_and_too_long():
    language = Syntax(examples(("甲乙", "l"), ("乙丙", "r")))
    assert language.interpret(tuple("甲乙丙")).status == "overlap"
    s = Syntax(ORDER)
    assert s.interpret(tuple("飛魚" + "兩次" * 6)).status == "limit"
    assert s.interpret(tuple("接".join(["碧波"] * 9))).status == "limit"
    for x in ((), ("",), ("A",) * 33, (False,)):
        with pytest.raises(ValueError):
            s.interpret(x)
    with pytest.raises(ValueError):
        questions(s, [tuple("碧波")], 0)


def test_inversion_and_lexical_hypotheses_do_not_need_known_operators():
    sample = [
        (("k",), ("0",)),
        (("r",), ("1",)),
        (("m",), ("2",)),
        (("k", "zz", "m"), ("0", "2")),
        (("r", "zz", "m"), ("1", "2")),
    ]
    for u, t in (("l", "p"), ("h", "s")):
        for first, out in (("k", "0"), ("r", "1")):
            sample.append(((first, "zz", "q", u), (out, t, t)))
    s = Syntax(sample, align=True)
    assert s.atoms[("l",)].inferred
    assert s.interpret(("q", "h")).output == ("s", "s")
    assert s.interpret(("q", "k")).output == ("0", "0")
    query = ("q", "h", "zz", "m")
    assert set(s.interpret(query).options) == {("s", "s", "2"), ("s", "2", "s", "2")}
    disambiguate = [(("q", "h", "zz", "r"), ("s", "s", "1")), (("q", "l", "zz", "k"), ("p", "p", "0"))]
    assert Syntax([*sample, *disambiguate], align=True).interpret(query).output == ("s", "s", "2")
    assert s.rules[("q", "")].direct == 0
    assert not Syntax(sample).interpret(("q", "k")).output


def test_every_short_concatenation_and_all_unique_inversions():
    for a, b in product((("u",), ("v",), ("u", "v"), ("v", "v")), repeat=2):
        seqs = [p for size in range(2, 9) for p in product((0, 1), repeat=size) if set(p) == {0, 1}]
        targets = {}
        for p in seqs:
            y = expand(p, (a, b))
            targets.setdefault(y, set()).add(p)
            assert solve_missing(p, (a, ()), 1, y) == b
            assert solve_missing(p, ((), b), 0, y) == a
        for y, expected in targets.items():
            assert hypotheses((a, b), y) == expected


def test_template_matching_with_both_prefix_and_suffix():
    assert list(spans(("w", "", "u", "", "o"), ("w", "", "x", "u", "", "o"))) == [((1, 3), (4, 5))]
    assert not list(spans(("w", "", "u", "", "o"), ("w", "", "u", "o")))
    assert not list(spans(("w", "", "z"), ("w", "")))
    assert list(spans(("", ""), ("", ""))) == [((0, 1), (1, 2))]


def test_an_unrelated_head_cannot_hide_a_precedence_cycle():
    frames = (("", "x"), ("z", ""), ("z", "", "x"))
    rows = tuple(Rule(f, ((0,),), (), 2, 2) for f in frames)
    wins = {(frames[0], frames[1]), (frames[1], frames[0])}
    answers = chart(("z", "", "x"), rows, wins)
    assert len(answers) == 3
