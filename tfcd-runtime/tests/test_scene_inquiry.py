"""Compare active scores with all twelve possible teacher responses per object."""

from copy import deepcopy

import pytest

from tfcd.action_trace import route
from tfcd.motor_phrases import turn_to
from tfcd.scene_inquiry import alternatives, choose, offer
from tfcd.scene_rules import LessonBook
from tfcd.tiles import BACK, FORWARD, STEP, Sight, Tile, clearance


def example():
    return Sight(
        (1, 7, 1), 15, 0, (Tile(6, 4, 2, 1), Tile(14, 2, 0, 1), Tile(0, 1, 0, 1), Tile(12, 1, 1, 0))
    )


def possibilities(v):
    for t in v.tiles:
        for program in range(4):
            facing = v.facing
            moves = b""
            for heading in route(v.origin, t.cell, program, v.side):
                moves += turn_to(facing, heading, 1) + bytes([STEP])
                facing = heading
            yield moves
            for op in (FORWARD, BACK):
                yield moves + bytes([op]) * clearance(v, t.cell, facing, op)


def test_information_score_agrees_with_learning_all_hypothetical_demonstrations():
    v = example()
    item = offer(v)
    assert item.words == (1, 7)
    b = LessonBook()
    for actions in list(possibilities(v))[:3]:
        choice = choose(b, (item,), set())
        before = [set(alternatives(b.clues.get(k))) for k in item.words]
        delta = 0
        for demo in possibilities(v):
            changed = deepcopy(b)
            changed.learn(v, demo)
            for prev, k in zip(before, item.words, strict=True):
                delta += len(prev - set(alternatives(changed.clues[k])))
            delta += sum(int(not x and bool(y)) for x, y in zip(b.costs, changed.costs, strict=True))
            delta += int(not b.reversal and bool(changed.reversal))
        assert choice.outcomes == 4 * 12 and choice.points == delta
        b.learn(v, actions)


def test_no_answer_is_needed_to_select_a_query():
    v = example()
    alternatives_ = (offer(v), offer(v), offer(v._replace(words=(23, 24, 25))))
    b = LessonBook()
    assert choose(b, alternatives_, set(), "shuffle").index == 0
    assert choose(b, alternatives_, set(), "contrast").index == 2
    assert choose(b, alternatives_, set(), "vocabulary").index == 2
    assert choose(b, alternatives_, {2}).index == 0
    assert choose(b, alternatives_, {0, 2}).index == 1
    with pytest.raises(ValueError):
        choose(b, alternatives_, {0, 1, 2})
    with pytest.raises(ValueError):
        offer(v._replace(words=(255,)))
    with pytest.raises(ValueError):
        choose(b, (offer(v, analyze=False),), set())
    assert not b.lessons
