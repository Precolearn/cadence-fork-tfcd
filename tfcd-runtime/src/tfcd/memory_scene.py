"""Use learned relative instructions to point back into real recorded transitions.

The renderer exposes explicit visual codes. Only the teacher knows which new
word denotes which physical attribute. A pointer does not reveal the axis.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

from .intervals import Event
from .scene_rules import Guide, Meaning
from .tiles import Sight, Tile

LAYOUT = (1, 4, 11, 14, 19, 22, 27, 35)
START = 30
ORIENTATION = 0
FORM = 0
HUE = 1


class Transition(NamedTuple):
    before: Event
    after: Event

    @property
    def distance(self) -> int:
        return self.after.at - self.before.at

    @property
    def axes(self) -> tuple[int, int]:
        return (self.before.state ^ self.after.state).bit_count() - 1, self.after.state >> 1

    @property
    def rank(self) -> int:
        return 1 + int(self.distance > 2) + int(self.distance > 4) + int(self.distance > 8)

    def tile(self, cell: int, rotation: int = 0) -> Tile:
        form, hue = self.axes
        return Tile(cell, self.rank, (form + rotation) % 3, (hue + rotation) % 4)


def transitions(source: Iterable[Event]) -> Iterator[Transition]:
    previous = None
    for event in source:
        if (
            type(event.at) is not int
            or type(event.state) is not int
            or event.at < 1
            or not 0 <= event.state < 8
            or type(event.first) is not bool
        ):
            raise ValueError("bad event")
        if previous is not None:
            if event.at - previous.at < 2:
                raise ValueError("invalid confirmation spacing")
            if not event.first:
                if event.state == previous.state:
                    raise ValueError("repeated confirmation")
                yield Transition(previous, event)
        previous = event


def board(items: tuple[Transition, ...], rotation: int = 0) -> tuple[Tile, ...]:
    if not 0 < len(items) <= len(LAYOUT):
        raise ValueError("grid capacity")
    return tuple(t.tile(LAYOUT[i], rotation) for i, t in enumerate(items))


@dataclass(frozen=True, slots=True)
class Pointing:
    """Retain alternative explanations of a term, without the original observation."""

    count: int = 0
    form: int | None = None
    hue: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.count) is not int
            or not 0 <= self.count < 2**32
            or (self.form is not None and (type(self.form) is not int or not 0 <= self.form < 3))
            or (self.hue is not None and (type(self.hue) is not int or not 0 <= self.hue < 4))
            or (not self.count and (self.form is not None or self.hue is not None))
            or (self.count == 1 and (self.form is None or self.hue is None))
        ):
            raise ValueError("invalid pointing evidence")

    def show(self, tile: Tile) -> Pointing:
        return Pointing(
            self.count + 1,
            tile.form if not self.count or self.form == tile.form else None,
            tile.hue if not self.count or self.hue == tile.hue else None,
        )

    @property
    def status(self) -> str:
        if not self.count:
            return "new"
        if self.form is None and self.hue is None:
            return "conflict"
        if self.form is not None and self.hue is not None:
            return "ambiguous"
        return "known"

    def meaning(self) -> Meaning | None:
        return Meaning(form=self.form, hue=self.hue) if self.status == "known" else None


def extend(guide: Guide, names: Mapping[int, Pointing]) -> Guide:
    entries = guide.lexicon.copy()
    for k, data in names.items():
        if type(k) is not int or k in entries or not 0 <= k < 255:
            raise ValueError("invalid name code")
        if concept := data.meaning():
            entries[k] = concept
    return replace(guide, lexicon=entries)


class Words(NamedTuple):
    go: tuple[int, ...]
    short: int
    long: int

    def query(self, tiles: tuple[Tile, ...], terms: tuple[int, ...], big: bool) -> Sight:
        return Sight((*self.go, self.long if big else self.short, *terms), START, ORIENTATION, tiles)
