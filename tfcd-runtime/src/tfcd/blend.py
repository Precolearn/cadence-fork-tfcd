"""Predict the next *different* confirmed state without retaining names or raw examples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

BASE = 1 << 16
WEIGHT = 1 << 24
SPACE = 8
MODES = ("均勻", "常見", "轉移", "變動部位", "逐部位", "折回", "兩步", "順序")
PRIOR = (WEIGHT // len(MODES),) * len(MODES)
TOTAL = BASE * WEIGHT
WINDOW = 160
SHARE = 128
Vector = tuple[int, ...]
Table = dict[Vector, list[int]]


def apportioned(masses: Sequence[int], total: int, *, unit: int = 0) -> Vector:
    """Largest remainders on positive entries. Zero support remains impossible."""
    if not masses or any(type(n) is not int or n < 0 for n in masses):
        raise ValueError("nonnegative integer masses required")
    den = sum(masses)
    left = total - unit * sum(n > 0 for n in masses)
    if left < 0 or not den:
        raise ValueError("not enough probability increments")
    quotients = []
    remainders = []
    for n in masses:
        q, r = divmod(left * n, den)
        quotients.append(q + int(n > 0) * unit)
        remainders.append(r)
    for j in sorted(range(len(masses)), key=remainders.__getitem__, reverse=True)[
        : total - sum(quotients)
    ]:
        quotients[j] += 1
    return tuple(quotients)


def first(row: Vector) -> int:
    return row.index(max(row))


def adapt(weights: Vector, evidence: Vector) -> Vector:
    paid = [w * p for w, p in zip(weights, evidence, strict=True)]
    amount = sum(paid)
    if not amount:
        raise ValueError("cannot update on a repeated state")
    return apportioned([len(paid) * (SHARE - 1) * a + amount for a in paid], WEIGHT)


class Forecast(NamedTuple):
    history: Vector
    weights: Vector
    votes: tuple[Vector, ...]
    mass: Vector

    @property
    def likely(self) -> int:
        return first(self.mass)

    def updated(self, next_mask: int) -> Vector:
        return adapt(self.weights, tuple(v[next_mask] for v in self.votes))


def signature(values: Vector) -> Vector:
    return tuple(values.index(v) for v in values)


class Counts:
    """One contribution per complete within-segment transition at depths 1, 2, 4."""

    def __init__(self) -> None:
        self.popular = [0] * SPACE
        self.shifts = [0] * SPACE
        self.sites = [[0, 0] for _ in range(6)]
        self.back = [0, 0]
        self.one: Table = {}
        self.two: Table = {}
        self.four: Table = {}

    def add(self, context: Vector, y: int, amount: int) -> None:
        x = context[-1]
        index = y
        if len(context) == 1:
            table = self.one
            self.popular[y] += amount
            self.shifts[x ^ y] += amount
            for bit in range(3):
                self.sites[bit * 2 + ((x >> bit) & 1)][(y >> bit) & 1] += amount
        elif len(context) == 2:
            table = self.two
            self.back[int(y == context[0])] += amount
        elif len(context) == 4:
            table = self.four
            index = context.index(y) if y in context else 4
            context = signature(context)
        else:
            raise ValueError("unsupported depth")
        row = table.setdefault(context, [0] * SPACE)
        row[index] += amount
        if row[index] < 0:
            raise RuntimeError("no such observation")
        if amount < 0 and not any(row):
            del table[context]

    def vote(self, tail: Vector) -> tuple[Vector, ...]:
        x = tail[-1]
        empty = [0] * SPACE
        one = self.one.get((x,), empty)
        two = self.two.get(tail[-2:], empty)
        form = self.four.get(signature(tail), empty)
        novel = SPACE - len(set(tail))
        sites = [self.sites[2 * b + ((x >> b) & 1)] for b in range(3)]
        masses = [[0] * SPACE for _ in MODES]
        for y in range(SPACE):
            if y == x:
                continue
            product = 1
            for bit, options in enumerate(sites):
                product *= 2 * options[(y >> bit) & 1] + 1
            match = len(tail) > 1 and y == tail[-2]
            back = (2 * self.back[int(match)] + 1) * (6 if match else 1)
            form_mass = (2 * form[tail.index(y)] + 1) * novel if y in tail else 2 * form[4] + novel
            raw = (
                1,
                2 * self.popular[y] + 1,
                2 * one[y] + 1,
                2 * self.shifts[x ^ y] + 1,
                product,
                back if len(tail) > 1 else 1,
                2 * two[y] + 1,
                form_mass,
            )
            for row, m in zip(masses, raw, strict=True):
                row[y] = m
        return tuple(apportioned(v, BASE, unit=1) for v in masses)


class Blend:
    """At most 160 four-bit tokens and eight weights are needed across a restart."""

    def __init__(self) -> None:
        self.rows = Counts()
        self.tail: Vector = ()
        self.events: list[int] = []
        self.weights = PRIOR
        self._forecast: Forecast | None = None

    def predict(self) -> Forecast:
        if not self.tail:
            raise ValueError("no current state")
        if self._forecast is None:
            votes = self.rows.vote(self.tail)
            mass = tuple(
                sum(p * w for p, w in zip(col, self.weights, strict=True))
                for col in zip(*votes, strict=True)
            )
            self._forecast = Forecast(self.tail, self.weights, votes, mass)
        return self._forecast

    def _append(self, y: int, start: bool) -> None:
        if len(self.events) == WINDOW:
            # After removing the oldest token exactly one prefix per depth can expire.
            for n in (1, 2, 4):
                if self.events[n] >= SPACE:
                    break
                # The cut might occur at position 3 (not one of our three depths).
                if n == 4 and self.events[3] >= SPACE:
                    break
                old = tuple(a % SPACE for a in self.events[:n])
                self.rows.add(old, self.events[n], -1)
            self.events.pop(0)
            self.events[0] |= SPACE
        if start:
            self.tail = ()
        for n in (1, 2, 4):
            if len(self.tail) >= n:
                self.rows.add(self.tail[-n:], y, 1)
        self.events.append(y + SPACE * int(start))
        self.tail = (*self.tail[-3:], y)
        self._forecast = None

    def push(self, y: int, *, start: bool = False) -> Forecast | None:
        if type(y) is not int or not 0 <= y < SPACE or type(start) is not bool:
            raise ValueError("expected one confirmed state")
        start = start or not self.events
        old = None if start else self.predict()
        if old is not None:
            if y == self.tail[-1]:
                raise ValueError("the state has not changed")
            self.weights = old.updated(y)
        self._append(y, start)
        return old

    def pack(self) -> dict[str, Any]:
        return dict(schema="tfcd.blend.v1", events=list(self.events), weights=list(self.weights))

    @classmethod
    def read(cls, v: dict[str, Any]) -> Blend:
        machine = cls()
        rows = v["events"]
        weights = v["weights"]
        if (
            type(rows) is not list
            or len(rows) > WINDOW
            or type(weights) is not list
            or len(weights) != len(MODES)
            or any(type(w) is not int or w < WEIGHT // (SHARE * len(MODES)) for w in weights)
            or sum(weights) != WEIGHT
        ):
            raise ValueError("invalid probability memory")
        for i, event in enumerate(rows):
            if type(event) is not int or not 0 <= event < 2 * SPACE or (i == 0 and event < SPACE):
                raise ValueError("unknown stored symbol")
            y = event % SPACE
            start = event >= SPACE
            if len(rows) < WINDOW:
                machine.push(y, start=start)
            elif not start and machine.tail[-1] == y:
                raise ValueError("duplicate movement")
            else:
                machine._append(y, start)
        if len(rows) == WINDOW:
            machine.weights = tuple(weights)
        if machine.pack() != v:
            raise ValueError("inconsistent movement memory")
        return machine
