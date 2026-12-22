"""Recalibrate visible codes by revisiting a few stable, already taught items."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import permutations, product
from typing import Literal, NamedTuple

from .tiles import Tile

Code = tuple[int, int]
Method = Literal["fixed", "skip", "active"]


class Palette(NamedTuple):
    forms: tuple[int, ...]
    hues: tuple[int, ...]

    def apply(self, code: Code) -> Code:
        return self.forms[code[0]], self.hues[code[1]]

    def recover(self, tiles: tuple[Tile, ...]) -> tuple[Tile, ...]:
        return tuple(
            Tile(t.cell, t.rank, self.forms.index(t.form), self.hues.index(t.hue)) for t in tiles
        )


BANK = tuple(Palette(f, h) for f, h in product(permutations(range(3)), permutations(range(4))))


class Probe(NamedTuple):
    reference: int
    reading: Code | None
    remaining: int


class Calibration(NamedTuple):
    remaining: int
    result: Palette | None
    history: tuple[Probe, ...]


def _check(pair: Code) -> None:
    if (
        type(pair) is not tuple
        or len(pair) != 2
        or type(pair[0]) is not int
        or type(pair[1]) is not int
        or not 0 <= pair[0] < 3
        or not 0 <= pair[1] < 4
    ):
        raise ValueError("invalid observation code")


def calibrate(
    anchors: dict[int, Code],
    observe: Callable[[int], Code | None],
    method: Method = "active",
    *,
    verify: bool = False,
) -> Calibration:
    """Assumes stable item identities and one bijective remapping per channel.

    With verify=True, also revisit redundant references if a unique hypothesis
    is reached. Even a second pass cannot detect a consistently mispaired source.
    """
    if method not in ("fixed", "skip", "active") or type(verify) is not bool:
        raise ValueError("invalid calibration method")
    for key, old in anchors.items():
        if type(key) is not int or key < 0:
            raise ValueError("invalid reference")
        _check(old)
    left = sorted(anchors)
    possible = BANK
    history = []
    while left and possible and (verify or len(possible) > 1):
        if method == "fixed" or len(possible) == 1:
            i = left[0]
        else:
            scores = []
            for idx in left:
                bucket = Counter(p.apply(anchors[idx]) for p in possible)
                if len(bucket) > 1:
                    scores.append((max(bucket.values()), sum(n * n for n in bucket.values()), idx))
            if not scores:
                if not verify:
                    break
                i = left[0]
            else:
                i = min(scores)[2] if method == "active" else scores[0][2]
        left.remove(i)
        current = observe(i)
        if current is not None:
            _check(current)
            possible = tuple(p for p in possible if p.apply(anchors[i]) == current)
        history.append(Probe(i, current, len(possible)))
    return Calibration(len(possible), possible[0] if len(possible) == 1 else None, tuple(history))
