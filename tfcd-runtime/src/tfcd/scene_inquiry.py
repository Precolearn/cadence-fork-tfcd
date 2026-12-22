"""Choose a request before the teacher is allowed to reveal a trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from .action_trace import route
from .scene_rules import LARGER, SMALLER, Clues, LessonBook, compare
from .tiles import UNKNOWN, Sight, neighbor

STRATEGIES = ("shuffle", "vocabulary", "contrast")
WIDTH = 16
REVERSAL = 20


class Offer(NamedTuple):
    words: tuple[int, ...]
    scores: tuple[int, ...]
    outcomes: int


@dataclass(frozen=True, slots=True)
class Choice:
    index: int
    points: int
    outcomes: int


def alternatives(clue: Clues | None) -> tuple[int, ...]:
    """One point per lexical restriction that still agrees with all evidence."""
    if clue is None:
        return tuple(range(WIDTH))
    mask = clue.forms | (clue.hues << 3)
    if clue.low == clue.seen:
        mask |= 1 << 7
    if clue.high == clue.seen:
        mask |= 1 << 8
    mask |= (clue.routes << 9) | (clue.contacts << 13)
    return tuple(i for i in range(WIDTH) if mask >> i & 1)


def offer(view: Sight, *, analyze: bool = True) -> Offer:
    """Count elimination opportunities for every intent, route and object.

    Each cell is equally likely *by design*. No label, teacher response,
    prediction, ID encoding or frequency of the correct solution enters here.
    """
    view.check()
    if UNKNOWN in view.words:
        raise ValueError("unknown training word")
    words = tuple(dict.fromkeys(view.words))
    if not analyze:
        return Offer(words, (), 1)
    scores = [0] * (REVERSAL + 1)
    occupied = {o.cell for o in view.tiles}
    for obj in view.tiles:
        order = compare(obj, view.tiles)
        for k in range(3):
            scores[k] += 12 * int(k != obj.form)
        for k in range(4):
            scores[3 + k] += 12 * int(k != obj.hue)
        scores[7] += 12 * int(order != SMALLER)
        scores[8] += 12 * int(order != LARGER)
        paths = [route(view.origin, obj.cell, i, view.side) for i in range(4)]
        for i, steps in enumerate(paths):
            scores[9 + i] += 3 * (4 - paths.count(steps))
            facing = view.facing
            for heading in steps:
                if (heading - facing) % 4 == 2:
                    scores[REVERSAL] += 3
                    break
                facing = heading
            facing = steps[-1] if steps else view.facing
            no_effect = 1
            for flag, direction in ((2, facing), (4, (facing + 2) % 4)):
                next_cell = neighbor(obj.cell, direction, view.side)
                if next_cell is None or next_cell in occupied:
                    no_effect |= flag
                else:
                    scores[WIDTH + obj.rank - 1] += 1
            for flag in (1, 2, 4):
                plausible = no_effect if no_effect & flag else flag
                for j in range(3):
                    scores[13 + j] += int(not plausible & (1 << j))
    return Offer(words, tuple(scores), 12 * len(view.tiles))


def choose(book: LessonBook, pool: tuple[Offer, ...], asked: set[int], mode: str = "contrast") -> Choice:
    if mode not in STRATEGIES:
        raise ValueError("unknown teaching strategy")
    if len(asked) >= len(pool):
        raise ValueError("no further requests")
    if mode == "shuffle":
        return Choice(next(i for i in range(len(pool)) if i not in asked), 0, 1)
    weights = {k: 4096 // (1 + c.seen) for k, c in book.clues.items()}
    masks = {k: alternatives(c) for k, c in book.clues.items()}
    all_terms = alternatives(None)
    gaps = [WIDTH + i for i, n in enumerate(book.costs) if not n]
    if not book.reversal:
        gaps.append(REVERSAL)
    best = None
    for i, item in enumerate(pool):
        if i in asked:
            continue
        if mode == "vocabulary":
            points = sum(weights.get(k, 4096) for k in item.words)
            denominator = 1
        else:
            gain = item.scores
            if not gain:
                raise ValueError("missing visible contrasts")
            points = sum(gain[j] for j in gaps)
            points += sum(gain[j] for word in item.words for j in masks.get(word, all_terms))
            denominator = item.outcomes
        if best is None or points * best.outcomes > best.points * denominator:
            best = Choice(i, points, denominator)
    if best is None:
        raise ValueError("no reachable example")
    return best
