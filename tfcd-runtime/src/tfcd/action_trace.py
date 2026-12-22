"""Parse executed motion into independent evidence about destination and manner.

This module has no access to the words of a language or the scorer's labels.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from .tiles import (
    BACK,
    FORWARD,
    LEFT,
    MAX_STEPS,
    RIGHT,
    SIDE,
    STEP,
    WAIT,
    Sight,
    Tile,
    clearance,
    neighbor,
)

# A route is a small program, not a memorized sequence of actions. Bit 0
# selects the first axis, bit 1 whether to take turns while both are needed.
ALL_ROUTES = 15
ALL_CONTACTS = 7
NOTHING = 0


@lru_cache(maxsize=6 * 6 * 6 * 6 * 4)
def route(origin: int, goal: int, program: int, side: int = SIDE) -> tuple[int, ...]:
    if not 0 <= program < 4:
        raise ValueError("unknown axis program")
    row, col = divmod(origin, side)
    gy, gx = divmod(goal, side)
    dx = gx - col
    dy = gy - row
    remaining = [abs(dx), abs(dy)]
    heading = [0 if dx >= 0 else 2, 1 if dy >= 0 else 3]
    axis = program & 1
    result = []
    while remaining[0] and remaining[1]:
        result.append(heading[axis])
        remaining[axis] -= 1
        if program & 2:
            axis ^= 1
    result.extend([heading[0]] * remaining[0])
    result.extend([heading[1]] * remaining[1])
    return tuple(result)


def candidates(origin: int, goal: int, observed: tuple[int, ...], side: int = SIDE) -> int:
    return sum(1 << i for i in range(4) if route(origin, goal, i, side) == observed)


class Stroke(NamedTuple):
    facing: int
    heading: int
    turns: bytes
    opcode: int
    pause: int

    @property
    def delta(self) -> int:
        return (self.heading - self.facing) % 4


class Showing(NamedTuple):
    target: Tile
    routes: int
    contacts: int
    cost: int
    strokes: tuple[Stroke, ...]


def parse(view: Sight, actions: bytes) -> Showing:
    if type(actions) is not bytes or not 0 < len(actions) <= MAX_STEPS:
        raise ValueError("bad demonstration size")
    at = view.origin
    facing = view.facing
    index = 0
    path = []
    strokes = []
    touch = NOTHING
    amount = 0
    while index < len(actions):
        start = index
        heading = facing
        while index < len(actions) and actions[index] in (LEFT, RIGHT):
            heading = (heading + (1 if actions[index] == RIGHT else -1)) % 4
            index += 1
        prefix = actions[start:index]
        if index == len(actions):
            raise ValueError("unfinished turn")
        op = actions[index]
        index += 1
        if op == STEP and not touch:
            dest = neighbor(at, heading, view.side)
            if dest is None:
                raise ValueError("step out of bounds")
            at = dest
            path.append(heading)
        elif op in (FORWARD, BACK) and touch in (NOTHING, op):
            if facing != heading:
                raise ValueError("contact direction changed")
            touch = op
            amount += 1
        else:
            raise ValueError("unknown or interleaved movement")
        skip = index
        while index < len(actions) and actions[index] == WAIT:
            index += 1
        strokes.append(Stroke(facing, heading, prefix, op, index - skip))
        facing = heading
    obj = view.at(at)
    if obj is None:
        raise ValueError("no object at end of walk")
    if touch:
        span = clearance(view, at, facing, touch)
        if not span or amount % span:
            raise ValueError("incomplete slide")
        cost = amount // span
        contacts = 2 if touch == FORWARD else 4
    else:
        cost = 0
        contacts = 1
        # If the boundary already prevents motion, the absence of a visible
        # push is not evidence against a push instruction.
        if not clearance(view, at, facing, FORWARD):
            contacts |= 2
        if not clearance(view, at, facing, BACK):
            contacts |= 4
    return Showing(
        obj, candidates(view.origin, at, tuple(path), view.side), contacts, cost, tuple(strokes)
    )
