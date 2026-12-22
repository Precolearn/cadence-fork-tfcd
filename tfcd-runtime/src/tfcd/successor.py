"""A bounded learner for repeated transformations and unreliable outcomes.

Two masks encode relative minimum path costs. Predicting a change affects
only the next experiment. It never counts as another observation.
"""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import NamedTuple

from .door_adapt import COLUMN, ONE_ROW, WIDTH
from .door_words import ALL, NAMES, SIZE, Lesson, Lexicon, Words

METHODS = ("remember", "project", "adaptive")
HISTORY = 6
WIDTH_BYTES = SIZE // 8
HEADER = struct.Struct("<8sBbB")


def advance(best: int, near: int, possible: int, agree: int, *, universe: int = ALL) -> tuple[int, int]:
    """Costs 0,1 and implicit 2. Presence is hard. Outcome disagreement costs one."""
    if (
        not 0 < best <= universe
        or not 0 <= near <= universe
        or best & near
        or not 0 < possible <= universe
        or not 0 <= agree <= universe
        or universe & (universe + 1)
    ):
        raise ValueError("invalid evidence masks")
    right = possible & agree
    wrong = possible ^ right
    other = universe ^ (best | near)
    zero = best & right
    one = (best & wrong) | (near & right)
    if zero:
        return zero, one
    two = (near & wrong) | (other & right)
    if one:
        return one, two
    three = other & wrong
    if two:
        return two, three
    return three, 0


@lru_cache(maxsize=1)
def _codes() -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.permutations(range(NAMES)))


@lru_cache(maxsize=1024)
def project(old: int, last: int) -> int:
    """Apply the inferred sensor substitution and link flips once more."""
    if not 0 <= old < SIZE or not 0 <= last < SIZE:
        raise ValueError("bad semantic state")
    a, first = divmod(old, WIDTH)
    b, second = divmod(last, WIDTH)
    pool = _codes()
    u, v = pool[a], pool[b]
    shifted = tuple(v[u.index(x)] for x in v)
    flip = first ^ second
    return pool.index(shifted) * WIDTH + (second ^ flip)


class Preference(NamedTuple):
    model: Lexicon
    source: str
    withheld: bool = False


@dataclass(frozen=True, slots=True)
class Successor:
    method: str = "adaptive"
    state: Lexicon = field(default_factory=Lexicon)
    near: int = 0
    history: tuple[int, ...] = ()
    score: int = 0

    def __post_init__(self) -> None:
        if (
            self.method not in METHODS
            or type(self.score) is not int
            or abs(self.score) > 2
            or type(self.near) is not int
            or not 0 <= self.near <= ALL
            or self.near & self.state.worlds
            or not 0 < self.state.worlds <= ALL
            or len(self.history) > HISTORY
            or any(type(h) is not int or not 0 <= h < SIZE for h in self.history)
            or any(x == y for x, y in itertools.pairwise(self.history))
            or (len(self.history) < 3 and self.score)
            or (self.history and (len(self.state.names) < NAMES - 1 or len(self.state.links) < 2))
        ):
            raise ValueError("invalid successor state")

    def prediction(self) -> int | None:
        if len(self.history) < 2:
            return None
        return project(self.history[-2], self.history[-1])

    def choose(self) -> Preference:
        best = self.state.worlds
        if not self.history or best.bit_count() == 1:
            return Preference(self.state, "current")
        latest = 1 << self.history[-1]
        if best & latest:
            return Preference(replace(self.state, worlds=latest), "latest")
        next_id = self.prediction()
        withheld = False
        if next_id is not None and self.method != "remember" and best & (1 << next_id):
            if self.method == "project" or self.score >= 0:
                return Preference(replace(self.state, worlds=1 << next_id), "prediction")
            withheld = True
        whole = rows = columns = 0
        for item in self.history:
            row, col = divmod(item, WIDTH)
            whole |= 1 << item
            rows |= ONE_ROW << (WIDTH * row)
            columns |= COLUMN << col
        for tag, group in (("whole", whole), ("both", rows & columns), ("row", rows)):
            if subset := best & group:
                return Preference(replace(self.state, worlds=subset), tag, withheld)
        return Preference(self.state, "current", withheld)

    def orientation(self, link: Words) -> bool | None:
        """When reusing a direction, include near-best alternatives too."""
        return replace(self.state, worlds=self.near | self.state.worlds).orientation(link)

    def _learn(self, lesson: Lesson) -> Successor:
        base = replace(self.state, worlds=ALL)
        visible = base.revise(lesson, reward=False)
        outcome = base.revise(lesson, presence=False)
        best, near = advance(self.state.worlds, self.near, visible.worlds, outcome.worlds)
        history = self.history
        score = self.score
        if best == self.state.worlds and best.bit_count() == 1:
            current = best.bit_length() - 1
            if not history or current != history[-1]:
                expected = self.prediction()
                if expected is not None:
                    score = max(-2, min(2, score + (1 if current == expected else -1)))
                history = (*history, current)[-HISTORY:]
        return Successor(self.method, replace(visible, worlds=best), near, history, score)

    def observe(self, lesson: Lesson | None) -> Successor:
        if lesson is None:
            return self
        lesson.validate()
        if self.state.frame is not None:
            return self._learn(lesson)
        new, shape = self.state.read(lesson.words)
        saved = self.state.initial
        if shape is None:
            return replace(self, state=replace(self.state, initial=saved or lesson))
        if saved is None:
            return self._learn(lesson)
        # Discovering a frame can make the retained first clause readable.
        base = replace(self, state=replace(self.state, frame=new.frame, initial=None))
        return base._learn(saved)._learn(lesson)

    def pack(self) -> bytes:
        header = HEADER.pack(b"TFCDS001", METHODS.index(self.method), self.score, len(self.history))
        return (
            header
            + struct.pack("<" + "H" * len(self.history), *self.history)
            + self.near.to_bytes(WIDTH_BYTES, "little")
            + self.state.pack()
        )

    @classmethod
    def unpack(cls, raw: bytes) -> Successor:
        if len(raw) < HEADER.size + WIDTH_BYTES + 373:
            raise ValueError("truncated successor memory")
        tag, method, score, n = HEADER.unpack_from(raw)
        if tag != b"TFCDS001" or method >= len(METHODS) or n > HISTORY:
            raise ValueError("invalid successor header")
        history = struct.unpack_from("<" + "H" * n, raw, HEADER.size)
        off = HEADER.size + 2 * n
        near = int.from_bytes(raw[off : off + WIDTH_BYTES], "little")
        state = Lexicon.unpack(raw[off + WIDTH_BYTES :])
        result = cls(METHODS[method], state, near, history, score)
        if result.pack() != raw:
            raise ValueError("noncanonical successor memory")
        return result
