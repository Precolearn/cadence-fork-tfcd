"""Resolve only the ambiguous part of a learned comparison on an event board."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from .scene_rules import LARGER, SMALLER, Guide, Response, referents
from .tiles import Sight, Tile


class Decision(NamedTuple):
    answer: Response
    evidence: tuple[tuple[int, int], ...]
    reason: str


# A confirmed change takes at least two observations. The last band is open.
INTERVALS: tuple[tuple[int, int | None], ...] = ((2, 2), (3, 4), (5, 8), (9, None))


def check_duration(tile: Tile, value: int) -> int:
    low, high = INTERVALS[tile.rank - 1]
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError("observation belongs to another grade")
    return value


def navigate(guide: Guide, view: Sight, tied: tuple[Tile, ...], winner: Tile) -> Response:
    """Only for walking in the event viewer. It does not model pushing obstacles."""
    remaining = tuple(t for t in view.tiles if t == winner or t not in tied)
    return guide.predict(view._replace(tiles=remaining))


def decide(guide: Guide, view: Sight, duration: Callable[[int], int], *, limit: int = 8) -> Decision:
    """Read only tied extrema. A read reveals one elapsed count and no other attribute."""
    if type(limit) is not int or not 0 <= limit <= 8 or len(view.tiles) > 8:
        raise ValueError("invalid event lookup")
    basic = guide.predict(view)
    if basic.status != "ambiguous":
        return Decision(basic, (), "coarse")
    parts = guide.describe(view)
    order = {p.relative for p in parts if p.relative}
    if order not in ({LARGER}, {SMALLER}) or {p.contact for p in parts if p.contact is not None} != {0}:
        return Decision(basic, (), "unsupported")
    options = referents(view, parts)
    biggest = LARGER in order
    low, high = INTERVALS[options[0].rank - 1]
    if low == high:
        return Decision(basic, (), "constant")
    bound = high if biggest else low
    seen: list[tuple[int, int]] = []
    at_edge = 0
    for item in options:
        if len(seen) == limit:
            return Decision(basic, tuple(seen), "budget")
        value = check_duration(item, duration(item.cell))
        seen.append((item.cell, value))
        if value == bound:
            at_edge += 1
            if at_edge == 2 and len(seen) < len(options):
                return Decision(basic, tuple(seen), "early")
    extreme = (max if biggest else min)(v for _, v in seen)
    winners = [o for o, (_, v) in zip(options, seen, strict=True) if v == extreme]
    if len(winners) != 1:
        return Decision(basic, tuple(seen), "tie")
    return Decision(navigate(guide, view, options, winners[0]), tuple(seen), "precise")
