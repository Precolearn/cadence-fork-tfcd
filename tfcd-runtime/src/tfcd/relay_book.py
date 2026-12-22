"""Retain witnessed walks, never store an inferred edge as an observation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Self

from .correspondence import LIMIT, Books, table, translate
from .play import BUDGET, CAPACITY, Map
from .play_space import INSTRUMENTS
from .relay import Choice, Contact, Search, enact, survey
from .relay_space import Rig
from .rhythm import number

STEPS = 128


@dataclass(frozen=True, slots=True)
class Walk:
    design: str
    seed: int
    initial: int
    contacts: tuple[Contact, ...] = ()

    @classmethod
    def fresh(cls, name: str, seed: int) -> Self:
        return cls(name, seed, Rig.make(name, seed).sense())

    @property
    def graph(self) -> Map:
        g = Map(self.initial)
        for c in self.contacts:
            old = g.expected(c.origin, c.key)
            if old is not None and old != c.observed:
                raise ValueError("nonstationary example")
            g.cells[4 * c.origin + c.key] = c.observed
            g.here = c.observed
            g.pressed += 1
        return g

    def resume(self, bank: Books = (), *, verify: bool = False) -> Rig:
        rig = Rig.make(self.design, self.seed)
        if self.initial != rig.sense() or len(self.contacts) > STEPS:
            raise ValueError("wrong walk")
        g = Map(self.initial)
        for c in self.contacts:
            if c.origin != g.here or rig.press(c.key) != c.observed:
                raise ValueError("wrong action")
            v = g.expected(c.origin, c.key)
            if v is not None:
                if (c.source, c.predicted) != ("observed", v) or v != c.observed:
                    raise ValueError("lost observation")
            elif c.source == "inferred":
                if not bank or c.predicted is None:
                    raise ValueError("missing basis")
                if verify and translate(bank, g).options(4 * c.origin + c.key) != (c.predicted,):
                    raise ValueError("no agreement on inferred edge")
            elif c.source != "open" or c.predicted is not None:
                raise ValueError("wrong origin")
            g.cells[4 * c.origin + c.key] = c.observed
            g.here = c.observed
        return rig

    @classmethod
    def train(cls, name: str, seed: int) -> Self:
        example = cls.fresh(name, seed)
        rig = example.resume()
        g = example.graph
        log: list[Contact] = []
        while g.known < CAPACITY:
            before = g.here
            steps = g.seek(rig.press, min(BUDGET, STEPS - len(log)))
            if not steps:
                raise ValueError("incomplete example")
            for s in steps:
                log.append(
                    Contact(
                        before, s.key, "open" if s.expected is None else "observed", s.expected, s.seen
                    )
                )
                before = s.seen
        return replace(example, contacts=tuple(log))

    def extend(self, result: Search) -> Self:
        if len(self.contacts) + len(result.contacts) > STEPS:
            raise ValueError("trial record full")
        return replace(self, contacts=self.contacts + result.contacts)

    def pack(self) -> list[Any]:
        return [self.design, self.seed, self.initial, [list(s) for s in self.contacts]]

    @classmethod
    def read(cls, raw: list[Any], bank: Books) -> Self:
        name, seed, start, steps = raw
        if len(steps) > STEPS:
            raise ValueError("trial record full")
        trace = []
        for origin, k, source, predicted, seen in steps:
            trace.append(
                Contact(
                    number(origin, 7),
                    number(k, 3),
                    source,
                    None if predicted is None else number(predicted, 7),
                    number(seen, 7),
                )
            )
        visit = cls(name, number(seed), number(start, 7), tuple(trace))
        visit.resume(bank, verify=True)
        return visit


@dataclass(frozen=True, slots=True)
class Library:
    old: tuple[Walk, ...]
    current: Walk | None = None
    archived: int = 0

    @classmethod
    def initialize(cls, seed: int) -> Self:
        return cls(tuple(Walk.train(name, seed + 7 * i) for i, name in enumerate(INSTRUMENTS)))

    @property
    def bank(self) -> Books:
        return tuple(table(w.graph) for w in self.old)

    @property
    def cost(self) -> int:
        return (
            sum(len(w.contacts) for w in self.old)
            + (len(self.current.contacts) if self.current else 0)
            + self.archived
        )

    def begin(self, name: str, seed: int) -> Self:
        prev = self.archived + (len(self.current.contacts) if self.current else 0)
        return replace(self, current=Walk.fresh(name, seed), archived=number(prev))

    def adopt(self) -> Self:
        episode = self.current
        if not episode or len(self.old) >= LIMIT:
            raise ValueError("no room for a new example")
        g = episode.graph
        if g.known != CAPACITY or translate(self.bank, g).candidates:
            raise ValueError("only a complete new mechanism may join")
        return replace(self, old=(*self.old, episode), current=None)

    def check(self, limit: int, *, verify: bool = False) -> tuple[Self, Search]:
        number(limit, BUDGET)
        current = self.current
        if not current or not limit:
            raise ValueError("no device or exploration budget")
        result = survey(
            self.bank,
            current.graph,
            current.resume(self.bank).press,
            min(limit, STEPS - len(current.contacts)),
            verify=verify,
        )
        return replace(self, current=current.extend(result)), result

    def try_out(self, choice: Choice) -> tuple[Self, Search]:
        current = self.current
        if (
            not current
            or not choice.active
            or not choice.active.path
            or len(current.contacts) + len(choice.active.path.keys) > STEPS
        ):
            raise ValueError("route missing or out of capacity")
        result = enact(self.bank, current.graph, current.resume(self.bank).press, choice)
        return replace(self, current=current.extend(result)), result

    def pack(self) -> list[Any]:
        return [
            [w.pack() for w in self.old],
            self.current.pack() if self.current else None,
            self.archived,
        ]

    @classmethod
    def read(cls, raw: list[Any], clock: int) -> Self:
        previous, today, saved = raw
        if not len(INSTRUMENTS) <= len(previous) <= LIMIT:
            raise ValueError("bad example count")
        bank: Books = ()
        records = []
        for i, entry in enumerate(previous):
            w = Walk.read(entry, bank if i >= len(INSTRUMENTS) else ())
            g = w.graph
            if i < len(INSTRUMENTS) and w.design != tuple(INSTRUMENTS)[i]:
                raise ValueError("wrong founder")
            if bank and translate(bank, g).candidates:
                raise ValueError("duplicate example")
            bank = (*bank, table(g))
            records.append(w)
        obj = cls(
            tuple(records), Walk.read(today, bank) if today is not None else None, number(saved, clock)
        )
        if obj.cost > clock or obj.pack() != raw:
            raise ValueError("inconsistent trial count")
        return obj
