"""A bounded suffix model of changes, learned without motion names or lookahead."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from .movement import SCALE, SITES, Code, checked

WINDOW = 160
DEPTH = 6
PAIRS = 16
STATES = 8
MAX = (1 << 63) - 1
Context = tuple[int, ...]


def number(x: object, upper: int = MAX) -> int:
    if type(x) is not int or not 0 <= x <= upper:
        raise ValueError("bad observation index")
    return x


def pattern(code: Code, *, relative: bool) -> int:
    """One bit per body site. Raw threshold 1 m/s² or half the walking reference."""
    threshold = 256 if relative else SCALE
    return sum(1 << j for j, m in enumerate(checked(code)[::10]) if m >= threshold)


def site_name(mask: int) -> str:
    number(mask, 7)
    return "、".join(s for i, s in enumerate(SITES) if mask >> i & 1) or "三處都未達門檻"


class Change(NamedTuple):
    second: int
    mask: int
    start: bool


class Foresight(NamedTuple):
    path: Context
    guess: int | None
    supported: int | None
    votes: tuple[int, ...]
    credit: int
    matched: tuple[int, ...]
    seconds: int | None
    simple: int | None
    deepest: int | None
    return_to: int | None
    latest: int | None
    last_three: int | None
    committee: int | None
    branches: int


def winner(values: tuple[int, ...]) -> int | None:
    # The first vote breaks ties. Do not let an absent vote favor any state.
    return max(values, key=values.count) if values else None


def combine(base: Counts | None, back: int | None) -> int | None:
    if base is None:
        return back
    return winner(tuple(v for v in (base.mode, back, base.latest, winner(base.tail)) if v is not None))


@dataclass(slots=True)
class Counts:
    votes: list[int] = field(default_factory=lambda: [0] * STATES)
    tail: tuple[int, ...] = ()
    wins: tuple[int, ...] = ()
    mode: int | None = None
    samples: int = 0
    latest: int | None = None

    def add(self, mask: int, simple: int | None, *, compare: bool) -> None:
        if compare and self.mode is not None and simple is not None:
            value = int(mask == self.mode) - int(mask == simple)
            self.wins = (*self.wins[1 - PAIRS :], value)
        self.votes[mask] += 1
        if not compare:
            self.tail = (mask, *self.tail[:2])
        self.latest = mask
        self.samples += 1
        # The newest tied successor wins. Only this counter has increased.
        if self.mode is None or self.votes[mask] >= self.votes[self.mode]:
            self.mode = mask

    @property
    def active(self) -> bool:
        return self.samples >= 4 and sum(self.wins) >= 2


def paths(c: Context) -> tuple[Context, ...]:
    return tuple(c[-n:] for n in range(1, len(c) + 1))


@dataclass(slots=True)
class Branches:
    nodes: dict[Context, Counts] = field(default_factory=dict)
    recent: Context = ()

    def push(self, ev: Change) -> None:
        if ev.start:
            self.recent = ()
        if self.recent:
            keys = paths(self.recent)
            base = self.nodes.get(keys[0])
            simple = combine(base, self.recent[-2] if len(self.recent) > 1 else None)
            for k in keys:
                if k not in self.nodes:
                    self.nodes[k] = Counts()
                self.nodes[k].add(ev.mask, simple, compare=len(k) > 1)
        self.recent = (*self.recent[1 - DEPTH :], ev.mask)

    @property
    def active(self) -> frozenset[Context]:
        return frozenset(k for k, n in self.nodes.items() if len(k) > 1 and n.active)

    def read(self, events: tuple[Change, ...]) -> Foresight:
        if not self.recent:
            raise ValueError("no current activity")
        keys = paths(self.recent)
        enabled = self.active
        selected = max(
            (k for k in keys if k in enabled), key=lambda k: sum(self.nodes[k].wins), default=keys[0]
        )
        empty = Counts()
        simple = self.nodes.get(keys[0], empty)
        node = self.nodes.get(selected, empty)
        deepest = next((self.nodes[k].mode for k in reversed(keys) if k in self.nodes), None)
        back = self.recent[-2] if len(self.recent) > 1 else None
        committee = combine(self.nodes.get(keys[0]), back)
        guess = node.mode if len(selected) > 1 else committee
        support = None
        if guess is not None and guess == node.mode:
            ranked = sorted(node.votes, reverse=True)
            if node.samples >= 3 and ranked[0] - ranked[1] >= 2 and 3 * ranked[0] >= 2 * node.samples:
                support = guess
        matches = []
        waits = []
        suffix: Context = ()
        for i, event in enumerate(events):
            if event.start:
                suffix = ()
            if event.mask == guess and suffix[-len(selected) :] == selected:
                matches.append(event.second)
                waits.append(event.second - events[i - 1].second)
            suffix = (*suffix[1 - DEPTH :], event.mask)
        delay = sorted(waits)[(len(waits) - 1) // 2] if waits else None
        return Foresight(
            selected,
            guess,
            support,
            tuple(node.votes),
            sum(node.wins),
            tuple(matches),
            delay,
            simple.mode,
            deepest,
            back,
            simple.latest,
            winner(simple.tail),
            committee,
            len(enabled),
        )


@dataclass(frozen=True, slots=True)
class Trail:
    elapsed: int = 0
    total: int = 0
    events: tuple[Change, ...] = ()
    cut: bool = True
    candidate: int | None = None

    @property
    def now(self) -> int | None:
        return self.events[-1].mask if self.events and not self.cut else None

    def interrupt(self) -> Trail:
        return replace(self, cut=True, candidate=None)

    def step(self, mask: int) -> Trail:
        current = number(mask, STATES - 1)
        t = number(self.elapsed + 1)
        if current == self.now or current != self.candidate:
            return replace(self, elapsed=t, candidate=None if current == self.now else current)
        events = (*self.events[1 - WINDOW :], Change(t, current, self.cut))
        if not events[0].start:
            events = (events[0]._replace(start=True), *events[1:])
        return Trail(t, self.total + 1, events, False)

    def build(self) -> Branches:
        b = Branches()
        for ev in self.events:
            b.push(ev)
        return b

    def forecast(self) -> Foresight | None:
        return self.build().read(self.events) if self.now is not None else None

    def pack(self) -> list[Any]:
        return [self.elapsed, self.total, list(self.events), self.cut, self.candidate]

    @classmethod
    def read(cls, row: list[Any]) -> Trail:
        elapsed, total, events, cut, candidate = row
        if type(cut) is not bool or len(events) != min(number(total, number(elapsed) // 2), WINDOW):
            raise ValueError("inconsistent activity history")
        if not events and not cut:
            raise ValueError("missing starting pattern")
        values = []
        prev: int | None = None
        last = 2 * (total - len(events))
        for t, v, first in events:
            if (
                type(first) is not bool
                or (not first and (prev is None or v == prev))
                or number(t, elapsed) < last + 2
            ):
                raise ValueError("invalid or unstable transition")
            last = t
            prev = number(v, STATES - 1)
            values.append(Change(t, v, first))
        result = cls(elapsed, total, tuple(values), cut, candidate)
        if candidate is not None and (last == elapsed or number(candidate, STATES - 1) == result.now):
            raise ValueError("inconsistent observation")
        return result
