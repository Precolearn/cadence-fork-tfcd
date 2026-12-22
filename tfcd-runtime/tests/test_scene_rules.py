"""Induce visual references and decompose movement without meaningful token IDs."""

from zlib import crc32

import pytest

from tfcd.lesson_store import CAPACITY, CHECK, pack, restore
from tfcd.motor_phrases import PLAIN, Phrase, possibilities, turn_to
from tfcd.scene_rules import LessonBook, Response, referents
from tfcd.tiles import BACK, FORWARD, LEFT, RIGHT, STEP, WAIT, Sight, Tile

GO, PRESS, DRAG, SMALL, BIG, EXTRA = 30, 31, 32, 40, 41, 66


def course():
    # Leave two free cells to the north and three to the south.
    for form in range(3):
        for hue in range(4):
            for action, act, n in ((GO, STEP, 0), (PRESS, FORWARD, 3), (DRAG, BACK, 2)):
                for compare in (SMALL, BIG):
                    for k in (1, 2, 3):
                        r = k + int(compare == BIG)
                        other = k + int(compare == SMALL)
                        obs = Sight(
                            (action, 20 + hue, compare, 10 + form),
                            0,
                            0,
                            (Tile(14, r, form, hue), Tile(17, other, form, hue)),
                        )
                        trace = bytes([STEP, STEP, RIGHT, STEP, STEP]) + bytes([act]) * (
                            n * (1 + int(r > 2))
                        )
                        yield obs, trace


@pytest.fixture
def book():
    b = LessonBook()
    for obs, trace in course():
        b.learn(obs, trace)
    return b


def new_query(motor=PRESS):
    # Of the two matching pieces, rank three is now the smaller one.
    return Sight((motor, 40, 11, 23), 6, 0, (Tile(9, 3, 1, 3), Tile(8, 1, 1, 0), Tile(20, 4, 1, 3)))


def test_combine_new_word_order_scene_and_relative_size(book):
    guide = book.compile()
    view = new_query()
    assert view.words not in {x.words for x, _ in course()}
    assert guide.predict(view) == Response(9, bytes([STEP] * 3 + [FORWARD] * 4), "plan")
    assert guide.predict(view, fixed=True).actions is None
    assert guide.predict(new_query(DRAG)).actions == bytes([STEP] * 3)
    assert guide.predict(view._replace(tiles=view.tiles[::-1])) == guide.predict(view)
    assert guide.predict(view._replace(words=(GO, 11, 23))).status == "ambiguous"
    assert guide.predict(view._replace(words=(GO, 11, 23, SMALL, BIG))).status == "no_target"
    assert guide.predict(view._replace(words=(GO, 11, 23, SMALL, 134))).status == "unknown"
    assert guide.predict(view._replace(words=(GO, PRESS, 11, 23, SMALL))).status == "intent"
    assert guide.predict(view._replace(origin=10)).status == "turn"
    assert guide.force == (1, 1, 2, 2)


def test_learn_position_of_one_new_manner_and_transfer_to_contact(book):
    aside = bytes([LEFT, RIGHT, RIGHT, LEFT])
    lesson = Sight((GO, SMALL, 10, 20, EXTRA), 0, 0, (Tile(7, 1, 0, 0), Tile(11, 2, 0, 0)))
    book.learn(lesson, aside + bytes([STEP, RIGHT]) + aside + bytes([STEP]))
    guide = book.compile()
    assert guide.lexicon[EXTRA].phrases == {Phrase(b"", aside, 0)}
    assert guide.lexicon[EXTRA].form is None
    query = new_query()
    modified = query._replace(words=(*query.words, EXTRA))
    actions = guide.predict(modified)
    assert actions.actions == (aside + bytes([STEP])) * 3 + (aside + bytes([FORWARD])) * 4
    assert guide.predict(modified, basic=True) == guide.predict(query)
    assert guide.predict(modified._replace(facing=3)).actions == bytes([RIGHT]) + actions.actions


def test_ambiguity_in_placement_left_open(book):
    spin = bytes([LEFT] * 4)
    obs = new_query(GO)
    one = obs._replace(words=(GO, 11, 23, SMALL, EXTRA))
    book.learn(one, (spin + bytes([STEP])) * 3)
    both = book.compile()
    assert both.predict(one).actions == (spin + bytes([STEP])) * 3
    turned = one._replace(facing=3)
    assert both.predict(turned).status == "manner"
    book.learn(turned, spin + bytes([RIGHT, STEP]) + (spin + bytes([STEP])) * 2)
    assert book.compile().predict(turned).status == "plan"
    assert possibilities(b"", 0, 0) == {PLAIN}
    assert turn_to(2, 0, 0) is None and turn_to(2, 0, 3) is None
    assert turn_to(2, 0, 1) == bytes([LEFT, LEFT])
    assert turn_to(2, 0, 2) == bytes([RIGHT, RIGHT])


def test_force_conflict_revokes_plan_and_survives_reload(book):
    view = new_query()
    original = book.compile()
    old = pack(book)
    book.learn(view, bytes([STEP, STEP, STEP, FORWARD, FORWARD]))
    assert original.predict(view).status == "plan"
    assert book.compile().predict(view).status == "force"
    assert restore(pack(book)).compile().predict(view).status == "force"
    assert restore(old).compile() == original


def test_edit_never_crosses_rejected_lesson_or_unknown_word(book):
    view = new_query(GO)
    old = pack(book)
    for req, moves in [
        (view, bytes([LEFT, STEP])),
        (view, bytes([STEP, STEP, STEP, WAIT])),
        (view._replace(words=(255,)), bytes([STEP] * 3)),
    ]:
        with pytest.raises(ValueError):
            book.learn(req, moves)
        assert pack(book) == old
    parts = book.compile().describe(view)
    assert not referents(view._replace(tiles=()), parts)


def test_compressed_sufficient_statistics_are_order_invariant(book):
    b = LessonBook()
    assert restore(pack(b)) == b
    shows = list(course())
    for i, (v, d) in enumerate(reversed(shows)):
        if not i % 23:
            b = restore(pack(b))
        b.learn(v, d)
    old = pack(book)
    assert restore(old) == book and old == pack(b)
    assert len(old) < CAPACITY
    for bad in (old[:-1], old + b"x", bytes([1]) * 100, b"", bytes(CAPACITY + 1)):
        with pytest.raises(ValueError):
            restore(bad)
    for corrupt in (b"xxxx" + old[4:-4], old[:-7], old[:-4] + b"x"):
        with pytest.raises(ValueError):
            restore(corrupt + CHECK.pack(crc32(corrupt)))
