"""Bounded, outcome-driven learner for a small family of latent two-clause commands.

Inputs are opaque word IDs and unrelated sensor IDs. A possible world maps six
argument slots bijectively to six sensors and independently orients two links.
Learn the changing slot and the links from recurring phrases, then only rule
worlds out using (a) what a full turn revealed and (b) one trial's outcome.
"""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass, replace
from functools import lru_cache

Words = tuple[int, ...]
Order = tuple[int, ...]
NAMES = 6
LINKS = 2
SIZE = 720 * (1 << LINKS)
ALL = (1 << SIZE) - 1


@lru_cache(maxsize=1)
def _masks() -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    rows = [[0] * NAMES for _ in range(NAMES)]
    directions = [0] * LINKS
    for i, mapping in enumerate(itertools.permutations(range(NAMES))):
        for pos, code in enumerate(mapping):
            rows[pos][code] |= 15 << (4 * i)
        directions[0] |= 10 << (4 * i)
        directions[1] |= 12 << (4 * i)
    return tuple(tuple(row) for row in rows), tuple(directions)


def _check(words: Words) -> None:
    if not 3 <= len(words) <= 15 or any(type(x) is not int or not 0 <= x < 256 for x in words):
        raise ValueError("invalid token sequence")


@dataclass(frozen=True, slots=True)
class Frame:
    """A single argument occurs strictly between two invariant subsequences."""

    start: Words
    end: Words

    @property
    def width(self) -> int:
        return len(self.start) + 1 + len(self.end)

    def argument(self, clause: Words) -> int:
        at = len(self.start)
        if clause[:at] != self.start or clause[at + 1 :] != self.end:
            raise ValueError("unrecognized single clause")
        return clause[at]

    def parse(self, words: Words) -> tuple[Words, Words]:
        n = self.width
        a = self.argument(words[:n])
        if len(words) == n:
            return (a,), ()
        if not 1 <= len(words) - 2 * n <= 3:
            raise ValueError("invalid gap between clauses")
        b = self.argument(words[-n:])
        if a == b:
            raise ValueError("expected two different arguments")
        return (a, b), words[n:-n]


def contrast(a: Words, b: Words) -> Frame | None:
    if len(a) != len(b) or not 3 <= len(a) <= 6:
        return None
    diffs = [i for i, v in enumerate(a) if v != b[i]]
    if len(diffs) != 1 or diffs[0] in (0, len(a) - 1):
        return None
    i = diffs[0]
    return Frame(a[:i], a[i + 1 :])


def infer(words: Words, previous: Words = ()) -> Frame | None:
    _check(words)
    if len(words) <= 6:
        return contrast(words, previous)
    matches = [
        frame
        for n in range(3, 7)
        if 1 <= len(words) - 2 * n <= 3 and (frame := contrast(words[:n], words[-n:])) is not None
    ]
    if len(matches) != 1:
        raise ValueError("ambiguous or unknown repeated clause")
    return matches[0]


@dataclass(frozen=True, slots=True)
class Reading:
    slots: Words
    link: int

    def possible(self, order: Order, *, literal: bool = False) -> int:
        """Subset of worlds that could have requested this ordered action."""
        if len(order) != len(self.slots):
            raise ValueError("wrong number of actions")
        rows, bits = _masks()
        a = rows[self.slots[0]]
        if len(order) == 1:
            return a[order[0]]
        b = rows[self.slots[1]]
        direct = a[order[0]] & b[order[1]]
        if literal:
            return direct
        swapped = a[order[1]] & b[order[0]]
        flip = bits[self.link]
        return (direct & ~flip) | (swapped & flip)


def _extend(known: Words, args: Words) -> Words:
    result = known + tuple(a for a in args if a not in known)
    if len(result) > NAMES:
        raise ValueError("too many names")
    return result


@dataclass(frozen=True, slots=True)
class Lesson:
    words: Words
    visible: Order
    complete: bool
    attempted: Order
    success: bool

    def validate(self) -> None:
        _check(self.words)
        if (
            not 1 <= len(self.visible) <= NAMES
            or len(set(self.visible)) != len(self.visible)
            or any(type(x) is not int or not 0 <= x < NAMES for x in self.visible)
            or len(self.attempted) != (1 if len(self.words) <= 6 else 2)
            or any(type(x) is not int or x not in self.visible for x in self.attempted)
            or len(set(self.attempted)) != len(self.attempted)
            or type(self.success) is not bool
            or type(self.complete) is not bool
        ):
            raise ValueError("incomplete or invalid physical attempt")


@dataclass(frozen=True, slots=True)
class Lexicon:
    frame: Frame | None = None
    names: Words = ()
    links: tuple[Words, ...] = ()
    worlds: int = ALL
    initial: Lesson | None = None

    def read(self, words: Words) -> tuple[Lexicon, Reading | None]:
        _check(words)
        f = self.frame or infer(words, self.initial.words if self.initial else ())
        if not f:
            return self, None
        args, link = f.parse(words)
        names = _extend(self.names, args)
        links = self.links + ((link,) if link and link not in self.links else ())
        if len(links) > LINKS:
            raise ValueError("too many links")
        shape = Reading(tuple(names.index(w) for w in args), links.index(link) if link else -1)
        return replace(self, frame=f, names=names, links=links), shape

    def masks(self, words: Words, visible: Order, *, literal: bool = False) -> dict[Order, int]:
        _, shape = self.read(words)
        if not shape:
            return {(i,): 0 for i in visible}
        return {
            p: self.worlds & shape.possible(p, literal=literal)
            for p in itertools.permutations(visible, len(shape.slots))
        }

    def orientation(self, link: Words) -> bool | None:
        if not self.worlds or link not in self.links:
            return None
        flip = _masks()[1][self.links.index(link)]
        if self.worlds & flip == self.worlds:
            return True
        if self.worlds & flip == 0:
            return False
        return None

    def revise(self, trial: Lesson, *, presence: bool = True, reward: bool = True) -> Lexicon:
        trial.validate()
        new, shape = self.read(trial.words)
        if shape is None:
            # One retained example suffices to contrast two single clauses.
            return replace(self, initial=self.initial or trial)
        if self.initial is not None:
            base = replace(self, frame=new.frame, initial=None)
            return base.revise(self.initial, presence=presence, reward=reward).revise(
                trial, presence=presence, reward=reward
            )
        remaining = self.worlds
        if presence and trial.complete:
            rows = _masks()[0]
            for pos in shape.slots:
                remaining &= sum(rows[pos][i] for i in trial.visible)
        if reward:
            hit = shape.possible(trial.attempted)
            remaining &= hit if trial.success else ~hit
        return replace(new, worlds=remaining)

    def pack(self) -> bytes:
        """Fixed 360-byte hypothesis bitset plus bounded token records."""

        def vec(v: Words) -> bytes:
            return bytes((len(v), *v))

        result = b"TFCDW001" + self.worlds.to_bytes(SIZE // 8, "little")
        result += vec(self.frame.start if self.frame else ()) + vec(self.frame.end if self.frame else ())
        result += vec(self.names) + bytes((len(self.links),)) + b"".join(vec(link) for link in self.links)
        t = self.initial
        if t is None:
            return result + b"\x00"
        return (
            result
            + vec(t.words)
            + vec(t.visible)
            + struct.pack("BBB", t.attempted[0], t.complete, t.success)
        )

    @classmethod
    def unpack(cls, data: bytes) -> Lexicon:
        if len(data) < 373 or len(data) > 416 or data[:8] != b"TFCDW001":
            raise ValueError("bad language memory")
        pos = 8 + SIZE // 8

        def take(n: int) -> bytes:
            nonlocal pos
            if pos + n > len(data):
                raise ValueError("short language memory")
            pos += n
            return data[pos - n : pos]

        def vec() -> Words:
            return tuple(take(take(1)[0]))

        worlds = int.from_bytes(data[8:pos], "little")
        a, b, names = vec(), vec(), vec()
        links = tuple(vec() for _ in range(take(1)[0]))
        w = vec()
        if w:
            visible = vec()
            tried, complete, reward = take(3)
            initial = Lesson(w, visible, bool(complete), (tried,), bool(reward))
            initial.validate()
            if len(w) > 6:
                raise ValueError("bad initial clause")
        else:
            initial = None
        if (
            bool(a) != bool(b)
            or len(a) + len(b) > 5
            or len(names) > NAMES
            or len(set(names)) != len(names)
            or len(links) > LINKS
            or len(set(links)) != len(links)
            or any(not 1 <= len(v) <= 3 for v in links)
            or (not a and (names or links or worlds != ALL))
            or (a and (not names or w))
        ):
            raise ValueError("bad stored grammar")
        result = cls(Frame(a, b) if a else None, names, links, worlds, initial)
        if result.pack() != data:
            raise ValueError("noncanonical language memory")
        return result
