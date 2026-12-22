"""Memory pointers are affirmative evidence, never an implicit label of every axis."""

import pytest

from tfcd.intervals import Event
from tfcd.memory_scene import LAYOUT, Pointing, Transition, Words, board, extend, transitions
from tfcd.scene_rules import LARGER, SMALLER, Guide, Meaning
from tfcd.tiles import Tile


def span(time, prev, current):
    return Transition(Event(2, prev, True), Event(2 + time, current, False))


def test_do_not_cross_gap_or_measure_unconfirmed_time():
    rows = tuple(
        transitions((Event(2, 5, True), Event(4, 3, False), Event(701, 7, True), Event(705, 0, False)))
    )
    assert len(rows) == 2
    assert [(r.distance, r.axes, r.rank) for r in rows] == [(2, (1, 1), 1), (4, (2, 0), 2)]
    assert [span(i, 0, 1).rank for i in (2, 3, 4, 5, 8, 9)] == [1, 2, 2, 3, 3, 4]
    assert board(rows)[0] == Tile(LAYOUT[0], 1, 1, 1)
    with pytest.raises(ValueError):
        board(rows * 5)
    with pytest.raises(ValueError):
        list(transitions([Event(2, 0, True), Event(3, 1, False)]))
    with pytest.raises(ValueError):
        list(transitions([Event(2, 3, True), Event(4, 3, False)]))


def test_singular_identification_conflict_and_changes_of_display_code():
    cues = Pointing()
    a, b, c = Tile(2, 2, 1, 1), Tile(3, 1, 1, 0), Tile(4, 1, 2, 1)
    assert cues.status == "new"
    first = cues.show(a)
    assert first.status == "ambiguous" and first.show(a).meaning() is None
    assert first.show(b).meaning() == Meaning(form=1)
    assert first.show(c).meaning() == Meaning(hue=1)
    assert first.show(b).show(c).status == "conflict"
    assert first.show(b).show(c).show(a).meaning() is None
    with pytest.raises(ValueError):
        Pointing(1, 1, None)


def test_apply_learned_relative_orders_and_refuse_ties():
    # A minimal stand-in for the earlier trained vocabulary.
    original = Guide(
        {0: Meaning(contact=0), 1: Meaning(relative=SMALLER), 2: Meaning(relative=LARGER)},
        (1, 1, 2, 2),
        (0,),
        1,
    )
    names = {12: Pointing().show(Tile(1, 2, 1, 1)).show(Tile(4, 1, 1, 0))}
    guide = extend(original, names)
    assert 12 not in original.lexicon
    with pytest.raises(ValueError):
        extend(original, {1: names[12]})
    items = (span(5, 5, 3), span(4, 0, 3), span(2, 1, 0))
    q = Words((0,), 1, 2).query(board(items), (12,), False)
    assert original.predict(q).status == "unknown"
    assert guide.predict(q).cell == LAYOUT[1]
    tied = board((span(3, 5, 3), items[1]))
    assert guide.predict(q._replace(tiles=tied)).status == "ambiguous"
    assert guide.predict(q._replace(tiles=board(items, 1))).cell == LAYOUT[2]
    shifted = extend(original, {12: Pointing().show(Tile(1, 2, 2, 2)).show(Tile(4, 1, 2, 1))})
    assert shifted.predict(q._replace(tiles=board(items, 1))).cell == LAYOUT[1]
