"""Join two resolved references before accessing either record's times."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Protocol

from .door_words import Words
from .memory_scene import LAYOUT, Transition


class Direction(Protocol):
    def orientation(self, link: Words) -> bool | None: ...


class Recall(NamedTuple):
    status: str
    sequence: tuple[int, ...]
    times: tuple[int, ...]
    chronological: bool | None


def order_by_link(
    model: Direction, link: Words, a: int | None, b: int | None, when: Callable[[int], tuple[int, int]]
) -> Recall:
    """Missing or unresolved clauses must not trigger a lookup."""
    reverse = model.orientation(link)
    if reverse is None:
        return Recall("unknown", (), (), None)
    if a is None or b is None:
        return Recall("unresolved", (), (), None)
    if type(a) is not int or type(b) is not int or a not in LAYOUT or b not in LAYOUT:
        raise ValueError("unknown memory location")
    if a == b:
        return Recall("same", (), (), None)
    sequence = (b, a) if reverse else (a, b)
    (s, t), (u, v) = (when(x) for x in sequence)
    if not all(type(x) is int and x >= 1 for x in (s, t, u, v)) or t - s < 2 or v - u < 2:
        raise ValueError("invalid event times")
    if t <= u:
        chronological = True
    elif v <= s:
        chronological = False
    else:
        return Recall("overlap", (), (), None)
    return Recall("ok", sequence, (t, v), chronological)


def recall(
    model: Direction, link: Words, items: tuple[Transition, ...], a: int | None, b: int | None
) -> Recall:
    def when(cell: int) -> tuple[int, int]:
        i = LAYOUT.index(cell)
        if not i < len(items) <= len(LAYOUT):
            raise ValueError("unknown memory location")
        t = items[i]
        return t.before.at, t.after.at

    return order_by_link(model, link, a, b, when)
