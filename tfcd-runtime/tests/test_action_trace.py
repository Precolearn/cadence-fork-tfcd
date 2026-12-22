"""Only actions and a visible grid may localize the target."""

import itertools

import pytest

from tfcd.action_trace import candidates, parse, route
from tfcd.tiles import BACK, FORWARD, LEFT, RIGHT, STEP, WAIT, Sight, Tile, neighbor


def test_programs_move_exactly_the_manhattan_distance():
    for start, end in itertools.product(range(36), repeat=2):
        for i in range(4):
            trace = route(start, end, i)
            assert candidates(start, end, trace) & (1 << i)
            assert len(trace) == abs(start % 6 - end % 6) + abs(start // 6 - end // 6)
            cell = start
            for heading in trace:
                cell = neighbor(cell, heading)
                assert cell is not None
            assert cell == end
    assert route(0, 15, 0) == (0, 0, 0, 1, 1)
    assert route(0, 15, 3) == (1, 0, 1, 0, 0)
    assert candidates(0, 3, (0, 0, 0)) == 15


def grid():
    return Sight((1,), 0, 0, (Tile(13, 4, 2, 3), Tile(31, 1, 2, 3)))


def test_distinguish_movement_force_from_distance():
    label = [STEP, RIGHT, STEP, STEP]
    s = parse(grid(), bytes([LEFT] * 4 + label + [FORWARD] * 4))
    assert s.target == grid().tiles[0] and s.contacts == 2 and s.cost == 2
    assert s.routes == 5 and len(s.strokes) == 7
    assert s.strokes[0].delta == 0 and s.strokes[0].turns == bytes([LEFT]) * 4
    assert s.strokes[1].delta == 1
    back = parse(grid(), bytes([*label, BACK, WAIT, BACK, WAIT]))
    assert back.contacts == 4 and back.cost == 1 and back.strokes[-1].pause == 1
    assert parse(grid(), bytes(label)).contacts == 1


def test_when_motion_cannot_happen_two_intents_still_fit():
    view = Sight((1,), 4, 0, (Tile(5, 2, 0, 0),))
    shot = parse(view, bytes([STEP]))
    assert shot.contacts == 3 and not shot.cost
    with pytest.raises(ValueError):
        parse(view, bytes([STEP, FORWARD]))


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        bytes([STEP]),
        bytes([LEFT]),
        bytes([LEFT, STEP]),
        bytes([17]),
        bytes([STEP, RIGHT, STEP, STEP, FORWARD]),
        bytes([STEP, RIGHT, STEP, STEP, BACK, FORWARD]),
        bytes([STEP, RIGHT, STEP, STEP, BACK, STEP]),
        bytes([STEP, RIGHT, STEP, STEP, RIGHT, BACK]),
    ],
)
def test_impossible_shows_have_no_lesson(bad):
    with pytest.raises(ValueError):
        parse(grid(), bad)
