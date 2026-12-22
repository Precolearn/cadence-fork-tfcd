"""Tests with invented surface forms and contradictory physical evidence."""

from dataclasses import replace

import pytest

from tfcd.door_adapt import COLUMN, METHODS, Learner
from tfcd.door_words import ALL, Lesson, Lexicon


def a(i):
    return (219, 15 + i, 7)


def b(left, right, join):
    return (*a(left), join, *a(right))


def initial():
    m = Lexicon()
    for i in range(6):
        m = m.revise(Lesson(a(i), tuple(range(6)), True, (i,), True))
    for k in (0, 1):
        m = m.revise(Lesson(b(0, 1, 30 + k), (0, 1), True, (0, 1), not k))
    assert m.worlds.bit_count() == 1
    return m


def test_contradiction_requires_physical_evidence_and_no_notice():
    same = initial()
    for kind in METHODS:
        learner = Learner(kind, same)
        assert learner.observe(None) == (learner, False)
        example = Lesson(b(0, 1, 30), (0, 1, 2, 3), True, (0, 1), False)
        updated, changed = learner.observe(example)
        assert changed
        assert bool(updated.state.worlds & same.worlds) == (kind == "fixed")
        assert Learner.unpack(updated.pack()) == updated
        assert len(updated.recent) == int(kind in ("parts", "whole"))
        if kind != "fixed":
            assert updated.state.worlds.bit_count() > 1


def test_preference_never_replaces_evidence():
    assert COLUMN.bit_count() == 720 and sum(COLUMN << i for i in range(4)) == ALL
    m = initial()
    remembered = (0, 5)

    def case(ids):
        possible = sum(1 << k for k in ids)
        return Learner("parts", replace(m, worlds=possible), remembered)

    for ids, want, kind in [
        ([0, 1, 4, 6], [0], "whole"),
        ([1, 4, 6, 11], [1, 4], "both"),
        ([2, 6, 10, 12], [2, 6, 12], "one"),
        ([10, 14], [10, 14], "current"),
    ]:
        model = case(ids)
        preferred, vote = model.choose()
        assert vote == kind and preferred.worlds == sum(1 << i for i in want)
        assert model.state.worlds == sum(1 << i for i in ids)
        assert model == Learner.unpack(model.pack())
    # A change can still be learned when the old rule being tried fails.
    model = case([0, 1, 2, 3])
    past = model.choose()[0]
    updated, changed = model.observe(Lesson(b(0, 1, 30), (0, 1), False, (0, 1), False))
    assert not changed and not (past.worlds & updated.state.worlds)
    assert updated.state.worlds == 10


def test_session_bound_and_roundtrip():
    m = initial()
    old = m.worlds.bit_length() - 1
    before = Learner("parts", m, (52, 18, 9, 15))
    incompatible = Lesson(a(0), (0, 1, 2, 3), True, (1,), True)
    after, hit = before.observe(incompatible)
    assert hit and after.recent == (18, 9, 15, old)
    again, _ = Learner("parts", m, (old, 8, 9)).observe(incompatible)
    assert again.recent == (8, 9, old)
    for k in METHODS:
        raw = Learner(k).pack()
        assert Learner.unpack(raw) == Learner(k)
        for corrupted in (
            raw[:5],
            raw[:8] + b"\xff" + raw[9:],
            raw + b"x",
            raw[:9] + bytes((5,)) + raw[10:],
        ):
            with pytest.raises(ValueError):
                Learner.unpack(corrupted)
    for recent in ((-1,), (0, 0), (2880,), tuple(range(5))):
        with pytest.raises(ValueError):
            Learner("whole", m, recent)
    with pytest.raises(ValueError):
        Learner("fresh", m, (7,))
