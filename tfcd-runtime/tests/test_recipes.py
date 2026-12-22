"""Counterexamples for unsupported rule changes, copied layouts and ambiguous nouns."""

import copy
from itertools import product

import pytest

from tfcd import recipes as R
from tfcd.materials import Skill, compose, explain
from tfcd.relations import Parallels, propose, witnesses
from tfcd.workrooms import room


def learn(world, source=None):
    n = R.Notebook()
    for k in range(401):
        alignment = Parallels.find(source, n)
        question = propose(n, alignment)
        if question is None:
            assert n.chart is not None
            return n, k
        lamp = world.sample(question.key, question.mask)
        assert not n.learn(question.key, question.mask, lamp, k + 1)
    raise ValueError("failed to finish")


def test_coverage():
    checked = 0
    for lamp in R.SLOTS:
        for rule in range(len(R.RULES)):
            if not R.LEGAL[lamp] >> rule & 1:
                continue
            remaining = R.LEGAL[lamp]
            proof = witnesses(lamp, rule)
            assert 1 <= len(proof) <= 3
            for mask in proof:
                assert not mask >> lamp & 1
                ok = bool(R.ACCEPT[mask] >> rule & 1)
                remaining = R.Test(1, mask, ok).filter(remaining)
            assert remaining == 1 << rule
            for mask in range(256):
                ok = bool(R.ACCEPT[mask] >> rule & 1)
                if ok:
                    assert any(mask & v == v and R.ACCEPT[v] >> rule & 1 for v in proof)
                elif not mask >> lamp & 1:
                    assert any(mask & v == mask and not R.ACCEPT[v] >> rule & 1 for v in proof)
            checked += 1
    assert checked == 400


@pytest.mark.parametrize(("revision", "independent"), [(0, False), (1, False), (0, True)])
def test_match(revision, independent):
    source, _ = learn(room(201, "track"))
    dest = room(201, "gear", revision, independent=independent)
    n, k = learn(dest, source)
    assert 8 < k < 80 and R.Notebook.read(n.pack(), k) == n
    for key, switch in n.switches.items():
        assert switch.known is not None
        for mask in range(256):
            assert bool(R.ACCEPT[mask] >> switch.known & 1) == bool(dest.sample(key, mask))
    if revision == 0 and not independent:
        prior = Parallels.find(source, n)
        for i, lamp in enumerate(room(201, "track").lamps):
            assert dest.lamps[i] in prior.meanings(lamp)


def test_ambiguity():
    n = R.Notebook()
    for i in R.SLOTS:
        n.add(i, R.Flash(i, chr(0x4E10 + i), R.MARKS[i] if i < 3 else ""), i + 1)
        n.learn(i, 0, n.at(i).identity, 10 + i)
    alternatives = Parallels.find(n, n)
    assert len(alternatives.matches) == 120
    assert alternatives.meanings(0) == (0,)
    assert alternatives.meanings(6) == (3, 4, 5, 6, 7)
    assert alternatives.ask(n) is None


def test_hypotheses_and_subgoals():
    n = R.Notebook()
    for i in R.SLOTS:
        n.add(i, R.Flash(i, chr(0x4E10 + i), R.MARKS[i] if i < 3 else ""), i + 1)
    assert explain(n, 4, blocked=1 << 4) == ("no", None)
    assert explain(n, 4)[0] == "unknown"
    expected = [(0,), (0,), (1, 2), (3,), (12,), (8,), (4,), (32,)]
    t = 8
    for p, terms in enumerate(expected):
        i = R.IDS[terms]
        for state in witnesses(p, i):
            good = any(q & state == q for q in terms)
            t += 1
            n.learn(p, state, n.at(p).identity if good else None, t)
    assert explain(n, 2, blocked=1)[0] == "yes"
    assert explain(n, 3, blocked=1)[0] == "no"
    for goal in R.SLOTS:
        answers = explain(n, goal)
        chain = answers[1]
        assert answers[0] == "yes" and chain
        scan = {0}
        for _ in range(len(chain.steps)):
            assert all(bit & (1 << goal) == 0 for bit in scan)
            scan = {
                state | (1 << i)
                for state, i in product(scan, R.SLOTS)
                if any(state & m == m for m in expected[i])
            }
        assert any(bit & (1 << goal) for bit in scan)
    pick = Skill.collect(t, n, (0, 1, 3, 5, 7))
    book = R.Notebook.read(n.pack(), t)
    assert pick.valid(book)
    assert book.learn(3, 3, None, t + 1)
    assert not pick.valid(book)
    assert all(book.at(i).known == n.at(i).known for i in R.SLOTS if i != 3)
    with pytest.raises(ValueError):
        Skill.read(pick.pack(), t + 1, book)


def test_invalid_memory():
    board, t = learn(room(219, "track"))
    for col, new in ((1, 9), (3, "壞"), (4, t + 1), (5, False), (6, [])):
        doc = copy.deepcopy(board.pack())
        doc[0][col] = new
        with pytest.raises(ValueError):
            R.Notebook.read(doc, t)
    with pytest.raises(ValueError):
        compose((), 1)


def test_outside_family():
    # A gate that fails even with all other inputs available is outside this family.
    n = R.Notebook()
    n.learn(0, R.ALL, R.Flash(0, "雨", "甲"), 1)
    old = n.pack()
    with pytest.raises(ValueError):
        n.learn(0, R.ALL ^ 1, None, 2)
    assert n.pack() == old
