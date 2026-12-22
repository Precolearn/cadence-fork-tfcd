"""Give the non-transfer predictor an explicit vote and bound speculative work."""

from __future__ import annotations

from typing import Any, NamedTuple, Self

from .analogy import DEPTH, MASS, Bank, adjust, mix
from .blend import TOTAL, WEIGHT, WINDOW, Blend, Vector, first
from .rhythm import number

SLEEP = 15
LOW = WEIGHT // 64
DEN = MASS * WEIGHT


class Choice(NamedTuple):
    tail: Vector
    original: Vector
    cold: Vector | None
    assisted: Vector | None
    proposal: Vector | None
    inner: int
    outer: int
    left: int
    mass: Vector

    @property
    def likely(self) -> int:
        return first(self.mass)

    @property
    def using(self) -> bool:
        return self.left == 0


class Rest:
    """Unscored starts never move the weights, sleep counter or evidence for a transition."""

    def __init__(self, source: Bank | None = None, *, economy: bool = True) -> None:
        if type(economy) is not bool:
            raise ValueError("invalid work policy")
        self.memory = Blend()
        self.source = Bank.read(source.pack()) if source else Bank()
        self.local = Bank()
        self.tail: Vector = ()
        self.inner = self.outer = WEIGHT // 2
        self.economy = economy
        self.left = 0
        self.wrong = False
        self._pending: Choice | None = None

    def predict(self) -> Choice:
        if self._pending is None:
            p = self.memory.predict().mass
            a = tuple(v * WEIGHT for v in p)
            if self.left:
                c = t = proposal = None
                result = tuple(v * WEIGHT for v in a)
            else:
                c = self.local.forecast(p, self.tail)
                t = self.local.forecast(p, self.tail, self.source) if self.source.rows else c
                proposal = mix(self.inner, c, t)
                result = mix(self.outer, a, proposal)
            self._pending = Choice(
                self.tail, p, c, t, proposal, self.inner, self.outer, self.left, result
            )
        return self._pending

    def _feedback(self, y: int, p: Choice) -> None:
        if p.proposal is not None and p.cold is not None and p.assisted is not None:
            self.inner = adjust(self.inner, p.cold[y], p.assisted[y])
            self.outer = adjust(self.outer, p.original[y] * WEIGHT, p.proposal[y])
            self.left = SLEEP if self.economy and self.outer <= LOW else 0
            self.wrong = False
        else:
            miss = p.likely != y
            if p.original[y] * 32 < TOTAL or (self.wrong and miss):
                self.left = 0
            else:
                self.left -= 1
            self.wrong = bool(self.left and miss)
        self.local.add(self.tail, y)

    def push(self, y: int, *, start: bool = False) -> Choice | None:
        number(y, 7)
        if type(start) is not bool:
            raise ValueError("a real boundary is required")
        prior = None if start or not self.tail else self.predict()
        if prior is not None and self.tail[-1] == y:
            raise ValueError("expected a new state")
        self.memory.push(y, start=start)
        if prior is None:
            self.tail = ()
        else:
            self._feedback(y, prior)
        self.tail = (*self.tail[1 - DEPTH :], y)
        self._pending = None
        return prior

    def pack(self) -> dict[str, Any]:
        return dict(
            schema="tfcd.rest.v1",
            memory=self.memory.pack(),
            source=self.source.pack(),
            local=self.local.pack(),
            inner=self.inner,
            outer=self.outer,
            economy=self.economy,
            left=self.left,
            wrong=self.wrong,
        )

    @classmethod
    def read(cls, row: dict[str, Any]) -> Self:
        result = cls(economy=row["economy"])
        result.source = Bank.read(row["source"])
        bank = Bank.read(row["local"])
        past = Blend.read(row["memory"])
        low = number(row["left"], SLEEP)
        inner = number(row["inner"], WEIGHT - 1)
        outer = number(row["outer"], WEIGHT - 1)
        wrong = row["wrong"]
        if (
            type(wrong) is not bool
            or (wrong and not 0 < low < SLEEP)
            or (low and (not result.economy or outer > LOW))
            or not inner
            or not outer
            or (not result.source.rows and inner != WEIGHT // 2)
        ):
            raise ValueError("invalid rest interval")
        if len(past.events) < WINDOW:
            for x in past.events:
                result.push(x % 8, start=x >= 8)
        else:
            result.local = bank
            result.memory = past
            result.inner, result.outer = inner, outer
            result.left, result.wrong = low, wrong
            for e in past.events[-DEPTH:]:
                result.tail = (*(result.tail if e < 8 else ()), e % 8)
        if result.pack() != row:
            raise ValueError("invalid forecast checkpoint")
        return result
