"""A string is taught by observing a completed path. Raw utterances are never control input."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Self

from .constructions import MAX_TEXT, Syntax
from .induction import Move, State, delta, point
from .rhythm import number
from .worlds import NAMES, SIZE

CAP = 64
RECENT = 12
LIMIT = 16
SHIFTS = {"右": delta(1), "上": delta(2), "左": delta(-1), "下": delta(-2)}
WORDS = {v: k for k, v in SHIFTS.items()}
TEACHING = ("personal", "tutor", "memory")
PRACTICE = ("trial", "miss")
METHODS = TEACHING + PRACTICE


def spelling(text: str) -> str:
    if not isinstance(text, str) or not 1 <= len(text) <= 80:
        raise ValueError("short utterance required")
    word = "".join(text.split()).lower()
    if len(word) > MAX_TEXT or re.fullmatch("[一-鿿a-z0-9]+", word) is None:
        raise ValueError("expected a literal expression")
    return word


def direction(code: str) -> list[Move]:
    if not isinstance(code, str) or not 1 <= len(code) <= LIMIT or any(w not in SHIFTS for w in code):
        raise ValueError("one to sixteen observed directions required")
    return [SHIFTS[k] for k in code]


def measured(a: State, b: State) -> str:
    d = tuple((j - i + SIZE // 2) % SIZE - SIZE // 2 for i, j in zip(a, b, strict=True))
    if d == (0, 0):
        return "·"
    if len(d) != 2 or (d[0], d[1]) not in WORDS:
        raise ValueError("non-unit displacement")
    return WORDS[d[0], d[1]]


class Page(NamedTuple):
    tick: int
    role: str
    world: str
    text: str
    goal: str
    keys: tuple[int, ...]
    path: tuple[State, ...]
    parent: str
    label: str = ""

    @property
    def actual(self) -> str:
        return "".join(measured(a, b) for a, b in zip(self.path[:-1], self.path[1:], strict=True))

    def pack(self) -> list[Any]:
        return [
            self.tick,
            self.role,
            self.world,
            self.text,
            self.goal,
            list(self.keys),
            [list(v) for v in self.path],
            self.parent,
            self.label,
        ]

    @classmethod
    def read(cls, row: list[Any], clock: int) -> Self:
        tick, role, world, text, goal, keys, states, parent, label = row
        if (
            role not in METHODS
            or world not in NAMES
            or not number(tick, clock)
            or spelling(text) != text
            or not isinstance(parent, str)
            or not re.fullmatch("[0-9a-f]{64}", parent)
            or not isinstance(label, str)
            or not isinstance(states, list)
            or not isinstance(keys, list)
            or not 2 <= len(states) <= LIMIT + 1
        ):
            raise ValueError("bad episode")
        direction(goal)
        page = cls(
            tick,
            role,
            world,
            text,
            goal,
            tuple(number(k, 3) for k in keys),
            tuple(point(v, SIZE) for v in states),
            parent,
            label,
        )
        if role == "memory":
            if keys or not label:
                raise ValueError("unknown source path")
        elif label or len(keys) != len(page.path) - 1 or len(keys) > tick:
            raise ValueError("incorrect movement count")
        actual = page.actual
        if role == "miss":
            if (
                len(actual) > len(goal)
                or actual[:-1] != goal[: len(actual) - 1]
                or actual[-1] == goal[len(actual) - 1]
            ):
                raise ValueError("invalid stop")
        elif goal != actual:
            raise ValueError("unverified effect")
        return page


@dataclass(frozen=True, slots=True)
class Workbook:
    lessons: tuple[Page, ...] = ()
    recent: tuple[Page, ...] = ()

    def taught(self) -> Syntax:
        return Syntax((tuple(p.text), tuple(p.actual)) for p in self.lessons)

    def pack(self) -> list[Any]:
        return [[p.pack() for p in collection] for collection in (self.lessons, self.recent)]

    def eligible(self, text: str, plan: str) -> None:
        if len(self.lessons) >= CAP or any(p.text == text and p.actual == plan for p in self.lessons):
            raise ValueError("duplicate teaching or lesson limit reached")

    def add(self, p: Page) -> Workbook:
        Page.read(p.pack(), p.tick)
        if any(group and p.tick <= group[-1].tick for group in (self.lessons, self.recent)):
            raise ValueError("out-of-order experience")
        if p.role in TEACHING:
            self.eligible(p.text, p.actual)
            return Workbook((*self.lessons, p), self.recent)
        return Workbook(self.lessons, (*self.recent[1 - RECENT :], p))

    def forget(self, tick: int) -> Workbook:
        number(tick)
        remaining = tuple(p for p in self.lessons if p.tick != tick)
        if len(remaining) == len(self.lessons):
            raise ValueError("no such demonstration")
        return Workbook(remaining, self.recent)

    @classmethod
    def read(
        cls,
        raw: list[Any],
        clock: int,
        models: Mapping[str, object],
        history: list[list[Any]],
        paths: Mapping[str, tuple[str, int, tuple[State, ...]]],
    ) -> Workbook:
        sources, trials = raw
        if len(sources) > CAP or len(trials) > RECENT or not (sources or trials):
            raise ValueError("lesson count")
        a = tuple(Page.read(x, clock) for x in sources)
        b = tuple(Page.read(x, clock) for x in trials)
        log = {row[0]: row for row in history}
        floor = min(log, default=clock + 1)
        out = cls()
        previous = 0
        for p in sorted((*a, *b), key=lambda q: q.tick):
            if p.world not in models or p.tick - len(p.keys) < previous:
                raise ValueError("unknown environment or overlapping demonstrations")
            if p.role == "memory":
                source = paths.get(p.label)
                if source is None or source[1] >= p.tick or (source[0], source[2]) != (p.world, p.path):
                    raise ValueError("missing source experience")
            for j, k in enumerate(p.keys):
                when = p.tick - len(p.keys) + 1 + j
                if when >= floor and log.get(when) != [
                    when,
                    p.world,
                    list(p.path[j]),
                    k,
                    list(p.path[j + 1]),
                ]:
                    raise ValueError("path conflicts with recent observations")
            out = out.add(p)
            previous = p.tick
        if out.lessons != a or out.recent != b:
            raise ValueError("wrong episode category")
        return out
