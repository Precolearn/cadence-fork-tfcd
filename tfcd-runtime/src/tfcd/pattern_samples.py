"""Unlabelled sequences made from confirmed public or current personal activity."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

from .diary import reading
from .motion_data import DURATIONS
from .patterns import MAX, MIN, shape
from .rhythm import Change, Trail, pattern


class Scene(NamedTuple):
    person: int
    stamps: tuple[int, ...]
    masks: tuple[int, ...]

    @property
    def key(self) -> str:
        return shape(self.masks)


@lru_cache(maxsize=3)
def events(person: int) -> tuple[Change, ...]:
    if type(person) is not int or not 1 <= person <= len(DURATIONS):
        raise ValueError("a bundled recording is required")
    t = Trail()
    observed = []
    for k in range(DURATIONS[person - 1]):
        s = pattern(reading(person, k), relative=True)
        now = t.step(s)
        if now.total > t.total:
            observed.append(now.events[-1])
        t = now
    return tuple(observed)


def window(person: int, rows: tuple[Change, ...]) -> Scene:
    if not MIN <= len(rows) <= MAX or any(v.start for v in rows[1:]):
        raise ValueError("incomplete or disconnected series")
    return Scene(person, tuple(v.second for v in rows), tuple(v.mask for v in rows))


def scenes(person: int) -> Iterator[Scene]:
    rows = events(person)
    for stop in range(MIN, len(rows) + 1):
        for length in range(MIN, min(stop, MAX) + 1):
            yield window(person, rows[stop - length : stop])


@lru_cache(maxsize=1)
def pool() -> dict[str, Scene]:
    """Only the first person can supply a question. Earliest occurrence breaks a tie."""
    cards: dict[str, Scene] = {}
    for item in scenes(1):
        cards.setdefault(item.key, item)
    return cards


def recent(trail: Trail) -> tuple[Scene, ...]:
    if trail.now is None:
        return ()
    rows = trail.events
    return tuple(
        window(0, rows[-n:])
        for n in range(MIN, min(MAX, len(rows)) + 1)
        if not any(item.start for item in rows[1 - n :])
    )


def example(kind: str, s: Scene) -> bool:
    """Optional external teacher. The learner sees the decision and the card alone."""
    a = s.masks
    if kind == "home":
        return a[-1] == a[0]
    if kind == "back":
        return a[-1] == a[-3]
    if kind == "fresh":
        return a[-1] not in a[:-1]
    if kind == "loop":
        return a[-1] == a[0] and len(set(a[:-1])) == len(a) - 1
    if kind == "detour":
        return a[0] == a[-1] and len(set(a)) >= 3
    raise ValueError("unknown teaching example")
