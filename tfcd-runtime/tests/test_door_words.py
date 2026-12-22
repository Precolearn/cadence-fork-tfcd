"""Grammar and local motion. No research wheels or external examples required."""

from itertools import permutations

import pytest

from tfcd.door_walk import FORWARD, LEFT, RIGHT, TOGGLE, Atlas, front, move, walk
from tfcd.door_words import ALL, Frame, Lesson, Lexicon, Reading, contrast, infer

ASSIGN = (2, 0, 4, 3, 1, 5)
A = (202, 133)
B = (81, 45)
X = (70, 76)


def clause(i):
    return (*A, 100 + i, 202)


def pair(i, j, link=B):
    return (*clause(i), *link, *clause(j))


def lesson(i):
    return Lesson(clause(i), tuple(range(6)), True, (ASSIGN[i],), True)


def base():
    model = Lexicon()
    for i in range(6):
        model = model.revise(lesson(i))
    return model


def test_extract_by_repetition_only():
    f = Frame(A, (202,))
    assert infer(clause(1)) is None
    assert infer(clause(1), clause(3)) == f == infer(pair(4, 5))
    assert f.parse(pair(0, 2)) == ((100, 102), B)
    assert f.parse(clause(0)) == ((100,), ())
    assert contrast(clause(1), clause(1)) is None
    for bad in [(), (9, 1, -1), pair(3, 3), pair(3, 2) * 2]:
        with pytest.raises(ValueError):
            infer(bad)
    with pytest.raises(ValueError):
        f.parse(clause(3)[:-1])
    with pytest.raises(ValueError):
        f.parse(pair(2, 3, ()))


def test_exhaustive_prediction_partition():
    for a, b in permutations(range(6), 2):
        for k in range(2):
            for literal in (False, True):
                observed = 0
                for code in permutations(range(6), 2):
                    worlds = Reading((a, b), k).possible(code, literal=literal)
                    assert worlds.bit_count() == 96
                    assert not observed & worlds
                    observed |= worlds
                assert observed == ALL


def test_direction_is_learned_from_outcomes():
    m = base()
    assert m.worlds.bit_count() == 4
    assert m.orientation(B) is None
    for link in (B, X):
        trial = Lesson(pair(0, 1, link), ASSIGN, True, (2, 0), link == X)
        m = m.revise(trial)
    assert m.worlds.bit_count() == 1 and m.orientation(B) and m.orientation(X) is False
    # A pair never attempted in training, both orders possible in the environment.
    assert m.masks(pair(4, 5), ASSIGN)[(5, 1)]
    assert m.masks(pair(4, 5), ASSIGN, literal=True)[(1, 5)]
    assert m.masks(pair(4, 5, X), ASSIGN)[(1, 5)]
    assert m.orientation((1, 2, 3)) is None
    # A third connector is unsupported, regardless of its length.
    with pytest.raises(ValueError):
        m.read(pair(1, 2, (19,)))


def test_one_bit_or_negative_evidence_and_incomplete_views():
    first = Lexicon().revise(lesson(0))
    assert first.initial == lesson(0)
    positive = first.revise(lesson(1))
    assert positive.worlds.bit_count() == 96
    q = Lesson(clause(2), (4, 5), False, (4,), False)
    assert positive.revise(q).worlds.bit_count() == 72
    assert positive.revise(q, reward=False).worlds == positive.worlds
    assert positive.revise(Lesson(clause(2), (4, 5), True, (4,), False)).worlds.bit_count() == 24
    assert not positive.revise(Lesson(clause(1), (0, 3), True, (3,), True)).worlds
    for invalid in [
        Lesson(clause(1), (5, 5), False, (5,), True),
        Lesson(clause(1), (1, 6), True, (1,), True),
        Lesson(pair(0, 1), (0, 2), True, (2,), False),
        Lesson(pair(0, 1), (0, 2), True, (2, 2), False),
        Lesson(clause(2), (0, 1), False, (3,), True),
    ]:
        with pytest.raises(ValueError):
            positive.revise(invalid)


def test_bounded_canonical_save_and_frozen_extension():
    for m in (
        Lexicon(),
        Lexicon().revise(lesson(0)),
        base(),
        base().revise(Lesson(pair(3, 4), ASSIGN, True, (1, 3), True)),
    ):
        raw = m.pack()
        assert len(raw) <= 416 and Lexicon.unpack(raw) == m
        for cut in range(len(raw)):
            with pytest.raises(ValueError):
                Lexicon.unpack(raw[:cut])
        with pytest.raises(ValueError):
            Lexicon.unpack(raw + b"!")
        m.masks(pair(3, 2, X), ASSIGN)
        assert m.pack() == raw
    with pytest.raises(ValueError):
        Lexicon.unpack(bytes(373))


class Floor:
    # Original tiny room. The start faces north. Only the forward ray is visible.
    def __init__(self):
        self.pose = (0, 0, 0)
        self.cells = {(0, 0): 1, (0, -1): 1, (0, -2): 5, (0, 1): 3}
        self.opened = []

    def see(self):
        view = bytearray(49)
        view[27] = 1
        pose = self.pose
        for n in range(1, 7):
            cell = self.cells.get(front(pose), 2)
            view[27 - n] = cell
            if cell != 1:
                break
            pose = move(pose, FORWARD)
        return bytes(view)

    def step(self, a):
        if a == TOGGLE:
            cell = front(self.pose)
            self.opened.append(self.cells[cell] - 3)
            self.cells[cell] += 6
        else:
            self.pose = move(self.pose, a)
        paid = self.opened == [0, 2]
        return self.see(), paid, paid


def test_active_survey_and_walk():
    m = base().revise(Lesson(pair(0, 1), ASSIGN, True, (2, 0), False))
    sim = Floor()
    result = walk(pair(0, 1), sim.see(), sim.step, m)
    assert result.outcome == "hit" and result.scans == 2
    assert result.selected == result.toggled == (0, 2)
    assert result.lesson() == Lesson(pair(0, 1), (2, 0), False, (0, 2), True)
    sim = Floor()
    full = walk(pair(0, 1), sim.see(), sim.step, m, survey=True)
    assert full.outcome == "hit" and full.scans == 3
    sim = Floor()
    literal = walk(pair(0, 1), sim.see(), sim.step, m, literal=True)
    assert literal.outcome == "miss" and literal.toggled == (2, 0)
    sim = Floor()
    sim.cells[(0, -2)] = 2
    unseen = walk(pair(0, 1), sim.see(), sim.step, m)
    assert unseen.outcome == "unseen" and unseen.lesson() is None and sim.opened == []


def test_no_credit_or_blame_for_interrupted_operations():
    sim = Floor()

    def abort(a):
        view, _, _ = sim.step(a)
        return view, False, a == TOGGLE

    t = walk(pair(0, 1), sim.see(), abort, Lexicon())
    assert t.outcome == "early" and not t.lesson()
    sim = Floor()
    stuck = walk(clause(0), sim.see(), lambda op: (sim.see(), False, False), base())
    assert stuck.outcome == "obstructed" and not stuck.lesson()
    atlas = Atlas()
    with pytest.raises(ValueError):
        atlas.see(bytes(49))
    with pytest.raises(ValueError):
        move((0, 0, 0), TOGGLE)
    p = (3, -5, 1)
    assert move(move(p, LEFT), RIGHT) == p
