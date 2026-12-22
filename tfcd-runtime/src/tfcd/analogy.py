"""Predict a change using only past results, with a separate channel for structural analogies."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple, Self

from .blend import TOTAL, WEIGHT, WINDOW, Blend, Vector, apportioned, first
from .patterns import ALPHABET, SHAPES, shape
from .rhythm import number

DEPTH = 6
STRENGTH = 8
LIMIT = 127
CONTEXTS = ("AB", *(s for s in SHAPES if len(s) <= DEPTH))
EMPTY: Vector = (0,) * (DEPTH + 1)
MASS = TOTAL * WEIGHT


class Frame(NamedTuple):
    """A context plus the correspondence between its local slots and concrete states."""

    key: str
    binding: Vector

    def slot(self, y: int) -> int:
        return self.binding.index(y) if y in self.binding else len(self.binding)


def suffixes(tail: Vector) -> Iterable[Frame]:
    for size in range(2, min(len(tail), DEPTH) + 1):
        items = tail[-size:]
        yield Frame("AB" if size == 2 else shape(items), tuple(dict.fromkeys(items)))


class Bank:
    """At most 75 rows. No raw state identifiers, sensor names or time units cross domains."""

    def __init__(self) -> None:
        self.rows: dict[str, Vector] = {}

    def count(self, frame: Frame, value: int) -> None:
        a = list(self.rows.get(frame.key, EMPTY))
        a[frame.slot(value)] += 1
        self.rows[frame.key] = tuple(v // 2 for v in a) if sum(a) > LIMIT else tuple(a)

    def add(self, history: Vector, value: int) -> None:
        for frame in suffixes(history):
            self.count(frame, value)

    def pack(self) -> dict[str, list[int]]:
        return {k: list(row) for k, row in sorted(self.rows.items())}

    @classmethod
    def read(cls, obj: dict[str, Any]) -> Self:
        out = cls()
        if not isinstance(obj, dict) or not set(obj).issubset(CONTEXTS):
            raise ValueError("unknown relation")
        for k, v in obj.items():
            if (
                type(v) is not list
                or len(v) != len(EMPTY)
                or any(type(n) is not int or not 0 <= n <= LIMIT for n in v)
                or not 0 < sum(v) <= LIMIT
                or v[ALPHABET.index(k[-1])]
                or any(v[len(set(k)) + 1 :])
            ):
                raise ValueError("invalid relation counts")
            out.rows[k] = tuple(v)
        return out

    def forecast(self, initial: Vector, tail: Vector, source: Bank | None = None) -> Vector:
        current = initial
        for frame in suffixes(tail):
            local = self.rows.get(frame.key, EMPTY)
            foreign = source.rows.get(frame.key, EMPTY) if source is not None else EMPTY
            if local == EMPTY and foreign == EMPTY:
                continue
            current = interpolate(current, frame, local, foreign)
        return current


def interpolate(prior: Vector, frame: Frame, local: Vector, foreign: Vector) -> Vector:
    """The last slot is shared equally among symbols absent from this particular history."""
    width = len(frame.binding)
    unseen = 8 - width
    den = STRENGTH + sum(foreign)
    values = []
    for y, p in enumerate(prior):
        if not p:
            values.append(0)
            continue
        k = frame.slot(y)
        mul = (unseen if k < width else 1) * TOTAL
        values.append((STRENGTH * unseen * p + local[k] * mul) * den + STRENGTH * foreign[k] * mul)
    return apportioned(values, TOTAL, unit=1)


def mix(g: int, local: Vector, loan: Vector) -> Vector:
    return tuple((WEIGHT - g) * v + g * w for v, w in zip(local, loan, strict=True))


def adjust(g: int, local: int, loan: int) -> int:
    if type(g) is not int or not 0 < g < WEIGHT or min(local, loan) <= 0:
        raise ValueError("unscored or unsupported observation")
    total = g * loan + (WEIGHT - g) * local
    return 1 + (WEIGHT - 2) * g * loan // total


class Outlook(NamedTuple):
    tail: Vector
    original: Vector
    local: Vector
    loan: Vector
    gate: int
    mass: Vector

    @property
    def likely(self) -> int:
        return first(self.mass)

    def updated(self, y: int) -> int:
        return adjust(self.gate, self.local[number(y, 7)], self.loan[y])


class Analogy:
    """Each task gets a fresh local learner and an immutable copy of the other task's statistics."""

    def __init__(self, source: Bank | None = None) -> None:
        self.memory = Blend()
        self.local = Bank()
        self.source = Bank() if source is None else Bank.read(source.pack())
        self.tail: Vector = ()
        self.gate = WEIGHT // 2
        self._last: Outlook | None = None

    def predict(self) -> Outlook:
        if self._last is None:
            p = self.memory.predict().mass
            cold = self.local.forecast(p, self.tail)
            warm = self.local.forecast(p, self.tail, self.source) if self.source.rows else cold
            self._last = Outlook(self.tail, p, cold, warm, self.gate, mix(self.gate, cold, warm))
        return self._last

    def push(self, y: int, *, start: bool = False) -> Outlook | None:
        number(y, 7)
        if type(start) is not bool:
            raise ValueError("invalid boundary")
        previous = None if start or not self.tail else self.predict()
        if previous is not None and y == self.tail[-1]:
            raise ValueError("a confirmed change is required")
        self.memory.push(y, start=start)
        if previous is None:
            self.tail = ()
        else:
            self.gate = previous.updated(y)
            self.local.add(self.tail, y)
        self.tail = (*self.tail[1 - DEPTH :], y)
        self._last = None
        return previous

    def pack(self) -> dict[str, Any]:
        return dict(
            schema="tfcd.analogy.v1",
            memory=self.memory.pack(),
            local=self.local.pack(),
            source=self.source.pack(),
            gate=self.gate,
        )

    @classmethod
    def read(cls, v: dict[str, Any]) -> Self:
        out = cls()
        out.source = Bank.read(v["source"])
        before = Blend.read(v["memory"])
        validated = Bank.read(v["local"])
        if len(before.events) < WINDOW:
            for e in before.events:
                out.push(e % 8, start=e >= 8)
        else:
            out.memory = before
            out.local = validated
            out.gate = number(v["gate"], WEIGHT - 1)
            if not out.gate or (not out.source.rows and out.gate != WEIGHT // 2):
                raise ValueError("unsupported transfer weight")
            for e in before.events[-DEPTH:]:
                out.tail = (*(out.tail if e < 8 else ()), e % 8)
        if out.pack() != v or type(v["gate"]) is not int:
            raise ValueError("inconsistent transfer record")
        return out
