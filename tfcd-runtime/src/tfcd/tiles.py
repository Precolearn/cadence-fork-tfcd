"""The narrow interface between a learner, a demonstrator, and a grid."""

from __future__ import annotations

from typing import NamedTuple

# Coordinates are in row-major order. The six motor opcodes share no
# namespace with words. Headings increase clockwise from east.
LEFT, RIGHT, WAIT, STEP, FORWARD, BACK = range(6)
SIDE = 6
MAX_WORDS, MAX_STEPS = 16, 384
UNKNOWN = 255


class Tile(NamedTuple):
    cell: int
    rank: int
    form: int
    hue: int


class Sight(NamedTuple):
    words: tuple[int, ...]
    origin: int
    facing: int
    tiles: tuple[Tile, ...]
    side: int = SIDE

    def check(self) -> None:
        if (
            not 0 < len(self.words) <= MAX_WORDS
            or any(type(t) is not int or not 0 <= t <= UNKNOWN for t in self.words)
            or type(self.origin) is not int
            or type(self.side) is not int
            or self.side not in (6, 12)
            or not 0 <= self.origin < self.side**2
            or type(self.facing) is not int
            or not 0 <= self.facing < 4
            or not 0 < len(self.tiles) <= self.side**2
            or len({o.cell for o in self.tiles}) != len(self.tiles)
            or any(
                any(type(x) is not int for x in o)
                or not 0 <= o.cell < self.side**2
                or not 1 <= o.rank <= 4
                or not 0 <= o.form < 3
                or not 0 <= o.hue < 4
                for o in self.tiles
            )
        ):
            raise ValueError("invalid observation")

    def at(self, cell: int) -> Tile | None:
        return next((t for t in self.tiles if t.cell == cell), None)


def neighbor(cell: int, heading: int, side: int = SIDE) -> int | None:
    if (heading == 0 and cell % side == side - 1) or (heading == 2 and cell % side == 0):
        return None
    dest = cell + (1, side, -1, -side)[heading]
    return dest if 0 <= dest < side**2 else None


def clearance(sight: Sight, cell: int, heading: int, contact: int) -> int:
    """Number of free cells for a continuous contact before the first obstacle."""
    if contact not in (FORWARD, BACK):
        raise ValueError("not a contact")
    direction = heading if contact == FORWARD else (heading + 2) % 4
    count = 0
    while (dest := neighbor(cell, direction, sight.side)) is not None and sight.at(dest) is None:
        cell = dest
        count += 1
    return count
