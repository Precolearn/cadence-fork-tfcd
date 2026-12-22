"""Consecutive samples to a sparse stream of confirmed distinct states."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

from .motion_data import DURATIONS, development
from .rhythm import number, pattern

GAP = 16
INVALID = 8
VALID = frozenset((*range(9), *range(16, 25)))


class Event(NamedTuple):
    at: int
    state: int
    first: bool


class Debounce(NamedTuple):
    stable: int | None = None
    seen: int | None = None

    def sample(self, code: int) -> tuple[Debounce, bool]:
        if type(code) is not int or code not in VALID:
            raise ValueError("invalid observation")
        y = code % GAP
        if y == INVALID:
            return Debounce(), False
        if code >= GAP:
            return Debounce(None, y), False
        if self.stable != y and self.seen == y:
            return Debounce(y, y), True
        return Debounce(self.stable, y), False

    @classmethod
    def read(cls, items: list[Any]) -> Debounce:
        stable, seen = items
        if stable is not None:
            number(stable, 7)
            if seen is None:
                raise ValueError("missing sample")
        if seen is not None:
            number(seen, 7)
        return cls(stable, seen)


def changes(data: Iterable[int]) -> Iterator[Event]:
    state = Debounce()
    for i, item in enumerate(data, 1):
        first = state.stable is None
        state, confirmed = state.sample(item)
        if confirmed:
            yield Event(i, item, first)


def movements() -> tuple[bytes, ...]:
    pos = 0
    archive = development()
    rows = []
    for n in DURATIONS:
        rows.append(bytes(pattern(x, relative=False) for x, _ in archive[pos : pos + n]))
        pos += n
    return tuple(rows)


def together(parts: Iterable[bytes]) -> bytes:
    data = bytearray()
    for part in parts:
        if part:
            data.append(part[0] | GAP)
            data.extend(part[1:])
    return bytes(data)
