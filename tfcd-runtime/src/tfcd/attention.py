"""Spend one question per accrued minute, using only motion seen so far."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .field import word_ok
from .grove import CAP, PER_WORD, Examples
from .movement import WIDTH, Code, checked
from .scout import coordinates, order, separation

SECONDS = 5
MINUTE = 60
WAIT = 180
PAST = 12
LIMIT = 100
NEVER = 1000000
MODES = ("observe", "minute", "lottery", "amplitude", "different", "attend")


def average(values: tuple[Code, ...]) -> Code:
    if not 1 <= len(values) <= SECONDS:
        raise ValueError("one to five recent observations required")
    return checked(
        tuple(sum(col) // len(values) for col in zip(*(checked(v) for v in values), strict=True))
    )


def strength(code: Code) -> int:
    """Three RMS amplitudes. Approximate log base two in eighths without floating point."""
    v = 128 + sum(checked(code)[::10])
    e = v.bit_length() - 1
    return (e - 6) * 8 + ((v << 3) >> e) - 8


class Match(NamedTuple):
    guess: str | None
    distance: int | None
    source: int | None
    alternative: str | None
    rival: int | None
    opposite: int | None

    @property
    def accepted(self) -> str | None:
        return (
            self.guess
            if self.distance is not None
            and self.distance < LIMIT
            and self.rival is not None
            and 5 * self.distance < 4 * self.rival
            else None
        )


class Index:
    def __init__(self, lessons: Examples):
        self.lessons = order(lessons)
        self.positions = tuple(coordinates(x) for _, x in self.lessons)
        self._matrix = np.asarray(self.positions, dtype=np.int32).reshape(-1, WIDTH)
        self._matrix.flags.writeable = False
        self.words = tuple(dict.fromkeys(w for w, _ in self.lessons))
        self._keys = np.asarray([self.words.index(w) for w, _ in self.lessons], dtype=np.int32)
        self._keys.flags.writeable = False

    def match(self, values: Code) -> Match:
        if not self.lessons:
            checked(values)
            return Match(None, None, None, None, None, None)
        row = np.asarray(coordinates(checked(values)), dtype=np.int32)
        distances = np.abs(self._matrix - row).sum(axis=1)
        i = int(distances.argmin())
        leader = self.lessons[i][0]
        best = int(distances[i])
        other = np.where(self._keys != self._keys[i], distances, NEVER)
        j = int(other.argmin())
        if int(other[j]) == NEVER:
            return Match(leader, best, i, None, None, None)
        alt = self.lessons[j][0]
        rival = int(other[j])
        return Match(leader if best < rival else None, best, i, alt, rival, j)

    def retire(self, word: str, values: Code, *, fifo: bool = False) -> int | None:
        """Remove one older near-duplicate within this word. Keep every other word."""
        if not word_ok(word) or (word not in self.words and len(self.words) >= CAP):
            raise ValueError("limited word memory")
        positions = [i for i, (w, _) in enumerate(self.lessons) if w == word]
        x = coordinates(checked(values))
        if len(positions) < PER_WORD:
            return None
        if fifo:
            return positions[0]
        rows = [self.positions[i] for i in positions] + [x]
        _, j, _ = min(
            (separation(a, b), j, i)
            for j, a in enumerate(rows[:-1])
            for i, b in enumerate(rows)
            if i != j
        )
        return positions[j]

    def taught(self, word: str, values: Code, *, fifo: bool = False) -> Index:
        gone = self.retire(word, values, fifo=fifo)
        keep = tuple(v for i, v in enumerate(self.lessons) if i != gone)
        return Index((*keep, (word, values)))


class Request(NamedTuple):
    due: int
    wait: int
    distance: int
    activity: int
    change: int
    score: int
    price: int
    ask: bool


@dataclass(frozen=True, slots=True)
class Allowance:
    elapsed: int = 0
    spent: int = 0
    history: tuple[Code, ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.elapsed) is not int
            or type(self.spent) is not int
            or self.elapsed < 0
            or self.elapsed % SECONDS
            or not 0 <= self.spent <= self.elapsed // MINUTE
            or len(self.history) != min(self.spent, PAST)
        ):
            raise ValueError("invalid question credit")
        for row in self.history:
            checked(row)

    def advance(
        self, sample: Code, match: Match, drift: int, *, mode: str = "attend", slot: int = 0
    ) -> tuple[Allowance, Request]:
        if (
            mode not in MODES
            or type(slot) is not int
            or not 0 <= slot < MINUTE // SECONDS
            or type(drift) is not int
            or drift < 0
        ):
            raise ValueError("bad scheduling parameters")
        now = self.elapsed + SECONDS
        due = now // MINUTE - self.spent
        wait = max(0, now - (self.spent + 1) * MINUTE)
        left = max(0, WAIT - wait)
        strength8 = strength(sample)
        position = coordinates(sample)
        distances = [separation(position, coordinates(v)) for v in self.history]
        if match.distance is not None:
            distances.append(match.distance)
        near = min(distances, default=LIMIT)
        if mode == "attend":
            score = (near + 10) * strength8 * 10 * WAIT
            price = 45 * (40 + drift) * 8 * left
        elif mode == "amplitude":
            score = strength8 * 10 * WAIT
            price = 120 * 8 * left
        elif mode == "different":
            score = near * WAIT
            price = 75 * left
        elif mode == "lottery":
            score, price = wait, slot * SECONDS
        else:
            score, price = 0, int(mode == "observe")
        ask = due > 0 and score >= price
        history = (*self.history, sample)[-PAST:] if ask else self.history
        return Allowance(now, self.spent + int(ask), history), Request(
            due, wait, near, strength8, drift, score, price, ask
        )


class Outcome(NamedTuple):
    context: Code
    match: Match
    request: Request | None


class Survey:
    """Observe one second at a time. The teacher only sees the question after prediction."""

    def __init__(
        self,
        memory: Index,
        *,
        mode: str = "attend",
        window: int = SECONDS,
        balance: Allowance = Allowance(),
        recent: tuple[Code, ...] = (),
    ):
        if mode not in MODES or window not in (1, SECONDS) or len(recent) > min(balance.elapsed, SECONDS):
            raise ValueError("invalid observation mode")
        self.memory = memory
        self.mode = mode
        self.window = window
        self.balance = balance
        self.pending: Code | None = None
        self.recent = tuple(checked(v) for v in recent)
        self.phase = 0
        self._earlier: tuple[Code, ...] = ()

    def interrupt(self) -> None:
        self.recent = ()
        self.phase = 0
        self.pending = None
        self._earlier = ()

    def observe(self, measurement: Code, *, slot: int = 0) -> Outcome:
        if type(slot) is not int or not 0 <= slot < MINUTE // SECONDS:
            raise ValueError("invalid query offset")
        self.recent = (*self.recent, checked(measurement))[-SECONDS:]
        context = average(self.recent[-self.window :])
        match = self.memory.match(context)
        req = None
        self.phase += 1
        if self.phase == SECONDS:
            drift = separation(coordinates(context), coordinates(self._earlier[0]))
            self.balance, req = self.balance.advance(context, match, drift, mode=self.mode, slot=slot)
            if req.ask:
                self.pending = context
            self.phase = 0
        self._earlier = (*self._earlier, context)[-2:]
        return Outcome(context, match, req)

    def teach(self, word: str | None, *, fifo: bool = False) -> None:
        if self.pending is None:
            raise ValueError("no question waiting for a label")
        if word is not None:
            self.memory = self.memory.taught(word, self.pending, fifo=fifo)
        self.pending = None
