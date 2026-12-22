"""Vary one, two or three requested sites with the same per-site budget every three rounds."""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Self

from .joint_rules import POSSIBLE, Deduction, Relations, unpack_reading
from .rhythm import number
from .selective import (
    ALL_SITES,
    BLANK,
    CONTEXTS,
    SITES,
    STRIDE,
    UNIT,
    WIDTH,
    Attention,
    History,
    Reading,
    Recent,
    association,
    local,
)

# One joint observation per four triads, with no spending from future seconds.
METHODS = ("pairs", "fixed", "adaptive")
MEMORY = 16
PERIOD = 12
TRIAD = 3
VISIBLE = tuple(tuple(i for i in SITES if (m >> i) & 1) for m in range(8))
HIDDEN = tuple(VISIBLE[ALL_SITES ^ m] for m in range(8))
EMPTY = (0, 0, 0)


class Plan(NamedTuple):
    mask: int
    kind: str
    risks: tuple[int, int, int]
    cost: int
    threshold: int


class Estimate(NamedTuple):
    plan: Plan
    measured: int
    direct: int
    proposed: int
    scores: tuple[int, int, int]
    changed: int | None
    reasoning: Deduction
    promoted: int


@dataclass(slots=True)
class Schedule:
    method: str = "adaptive"
    rounds: int = 0
    used: int = 0
    booked: int = -1
    costs: tuple[int, ...] = ()
    singles: tuple[int, int, int] = EMPTY

    def request(self, risks: tuple[int, int, int]) -> Plan:
        offset = self.rounds % PERIOD
        start = not offset % TRIAD
        one = min(HIDDEN[self.used], key=lambda i: (risks[i], (i - self.rounds) % 3))
        priority = min(SITES, key=lambda i: (-risks[i], (i - self.rounds) % 3))
        cost = sum(risks) - risks[priority]
        cutoff = sorted(self.costs)[(len(self.costs) - 1) // 4] if self.costs else UNIT
        if self.method not in METHODS:
            raise ValueError("unknown sensing schedule")
        if self.method == "fixed":
            choose = not offset
        else:
            choose = (
                self.method == "adaptive"
                and self.booked < 0
                and start
                and (cost <= cutoff or offset == 9)
            )
        if choose:
            return Plan(1 << priority, "single", risks, cost, cutoff)
        if self.booked == offset // TRIAD and offset % TRIAD == 1:
            return Plan(ALL_SITES, "joint", risks, cost, cutoff)
        return Plan(ALL_SITES ^ (1 << one), "pair", risks, cost, cutoff)

    def commit(self, plan: Plan) -> None:
        t = self.rounds
        if t % TRIAD == 0:
            self.costs = (*self.costs[1 - MEMORY :], plan.cost)
        if plan.kind == "single":
            self.booked = t % PERIOD // TRIAD
            a, b, c = self.singles
            self.singles = (a + int(plan.mask == 1), b + int(plan.mask == 2), c + int(plan.mask == 4))
        self.used |= ALL_SITES ^ plan.mask
        self.rounds += 1
        if self.rounds % TRIAD == 0:
            if self.used != ALL_SITES:
                raise ValueError("uneven sampling")
            self.used = 0
        if not self.rounds % PERIOD:
            self.booked = -1

    @property
    def joint(self) -> int:
        return sum(self.singles) - int(self.pending)

    @property
    def pending(self) -> bool:
        return self.booked == self.rounds % PERIOD // TRIAD and self.rounds % TRIAD == 1

    def seen(self, i: int) -> int:
        return self.rounds - self.rounds // 3 - ((self.used >> i) & 1)

    def together(self, i: int, j: int) -> int:
        # All completed triads contain each pair once. The joint triad also
        # contains a second reading of the pair opposite its single site.
        k = 3 - i - j
        base, tail = divmod(self.rounds, 3)
        extra = self.singles[k]
        if tail and self.booked == self.rounds % PERIOD // TRIAD:
            return base + extra + int(tail == 2) - int(not (self.used >> k & 1))
        return base + extra + (self.used >> k & 1)

    def pack(self) -> list[Any]:
        return [self.method, self.rounds, self.used, self.booked, list(self.costs), list(self.singles)]

    @classmethod
    def read(cls, raw: list[Any]) -> Self:
        method, n, used, booked, costs, singles = raw
        a, b, c = singles
        if method not in METHODS or type(booked) is not int or not -1 <= booked <= 3:
            raise ValueError("unrecognized schedule")
        t = number(n)
        block, partial = divmod(t, PERIOD)
        tail = partial % 3
        expected = 0 if method == "pairs" else block + int(booked >= 0)
        result = cls(
            method,
            t,
            number(used, 7),
            booked,
            tuple(number(v, UNIT) for v in costs),
            (number(a, t), number(b, t), number(c, t)),
        )
        if (
            (booked >= 0 and booked * TRIAD >= partial)
            or (method == "pairs" and booked >= 0)
            or (method != "pairs" and partial >= 10 and booked < 0)
            or (method == "fixed" and partial > 0 and booked != 0)
            or expected != sum(result.singles)
            or len(result.costs) != min(MEMORY, (t + 2) // 3)
            or any(v < 2 for v in result.costs)
            or used.bit_count() != tail + int(result.pending)
            or (
                booked >= 0
                and booked == partial // TRIAD
                and any(not result.singles[i] for i in HIDDEN[used])
            )
            or result.pack() != raw
        ):
            raise ValueError("invalid allocation")
        return result


def marginal(a: Attention, past: History, mask: int, bits: int, i: int) -> int:
    p = a.prior(i, past[i])
    sensors = VISIBLE[mask]
    if len(sensors) == 1:
        return a.smooth(association(i, sensors[0], past, bits), p, 12)
    up = UNIT - p
    down = p
    for j in sensors:
        score = a.smooth(association(i, j, past, bits), p, 12)
        up *= score
        down *= UNIT - score
    return min(UNIT - 1, max(1, (up * UNIT + (up + down) // 2) // (up + down)))


def predict(
    a: Attention, past: History, mask: int, bits: int, options: int
) -> tuple[int, int, tuple[int, int, int]]:
    scores = [UNIT * ((bits >> j) & 1) for j in SITES]
    direct = bits
    for i in HIDDEN[mask]:
        v = scores[i] = marginal(a, past, mask, bits, i)
        y = int(v > UNIT // 2 or (v == UNIT // 2 and past[i].bit))
        direct |= y << i
    answer = direct
    if not (options >> direct) & 1:
        # Minimal expected number of wrong bits under the marginal forecasts.
        def loss(y: int) -> tuple[int, int, int]:
            return (
                sum(UNIT - scores[j] if (y >> j) & 1 else scores[j] for j in HIDDEN[mask]),
                (y ^ direct).bit_count(),
                y,
            )

        answer = min(POSSIBLE[options], key=loss)
    return direct, answer, (scores[0], scores[1], scores[2])


def learn(a: Attention, past: History, mask: int, bits: int) -> int | None:
    changed = None
    for i in VISIBLE[mask]:
        y = bits >> i & 1
        prev = past[i]
        if prev.age == 1:
            changed = (changed or 0) | (int(y != prev.bit) << i)
        a.add(i * STRIDE, y)
        if prev.age:
            a.add(i * STRIDE + 1 + prev.bit, y)
        a.add(local(i, prev), y)
        for j in VISIBLE[mask]:
            if j != i:
                a.add(association(i, j, past, bits), y)

    def new(i: int) -> Recent:
        return past[i].observe(bits >> i & 1 if (mask >> i) & 1 else None)

    a.recent = (new(0), new(1), new(2))
    return changed


def validate_counts(book: Schedule, a: Attention) -> None:
    def check(n: int, seen: int) -> None:
        if n > seen or (seen != n and (seen <= 254 or n < 127)):
            raise ValueError("unreachable observation count")

    counts = [a.counts[k] + a.counts[k + 1] for k in range(0, WIDTH, 2)]
    if any(n > 254 for n in counts):
        raise ValueError("pair count too large")
    tail = book.rounds % 3
    active = sum(1 << i for i, c in enumerate(a.recent) if c.age == 1)
    if (not book.rounds and active) or (
        book.rounds
        and active.bit_count()
        != (1 if book.pending else 3 if tail == 2 and book.booked == book.rounds % PERIOD // 3 else 2)
    ):
        raise ValueError("wrong number of recent sites")
    if tail and (ALL_SITES ^ active) & ~book.used:
        raise ValueError("wrong recent omissions")
    for i, cue in enumerate(a.recent):
        observed = book.seen(i)
        if cue.age + cue.run > book.rounds + 1 or cue.run > observed or (tail != 1 and cue.age == 3):
            raise ValueError("invalid recent value")
        start = i * STRIDE
        check(counts[start], observed)
        check(sum(counts[start + 3 : start + 3 + CONTEXTS]), observed)
        if sum(counts[start + 1 : start + 3]) > observed:
            raise ValueError("invalid marginal counts")
        for j in SITES:
            if i == j:
                continue
            pos = start + 3 + CONTEXTS + 4 * (j - int(j > i))
            check(
                sum(sum(counts[k : k + 4]) for k in range(pos, pos + 8 * CONTEXTS, 8)),
                book.together(i, j),
            )


def validate_rules(rules: Relations, book: Schedule, ledger: dict[int, int]) -> None:
    times: dict[int, int] = {}
    for t in ledger:
        block, offset = divmod(t - 1, PERIOD)
        if (
            offset % TRIAD != 1
            or book.method == "pairs"
            or (book.method == "fixed" and offset != 1)
            or (block == book.rounds // PERIOD and offset // 3 != book.booked)
            or times.setdefault(block, t) != t
        ):
            raise ValueError("witness outside the joint schedule")
    if len(times) > book.joint or any(r.promoted * 8 > book.joint for r in rules.tables):
        raise ValueError("more rules than observations")
    last_was_joint = book.rounds % 3 == 2 and book.booked == book.rounds % PERIOD // 3
    if last_was_joint and (
        book.rounds not in ledger
        or any(not any(w and w.recent == book.rounds for w in r.rows) for r in rules.tables)
    ):
        raise ValueError("lost joint sample")


@dataclass(slots=True)
class Joint:
    schedule: Schedule = field(default_factory=Schedule)
    associations: Attention = field(default_factory=Attention)
    rules: Relations = field(default_factory=Relations)

    def request(self) -> Plan:
        a = self.associations

        def risk(i: int) -> int:
            v = a.prior(i, a.recent[i])
            return min(v, UNIT - v)

        return self.schedule.request((risk(0), risk(1), risk(2)))

    def receive(self, reading: Reading, *, gap: bool) -> Estimate:
        plan = self.request()
        mask, bits = unpack_reading(reading)
        if mask != plan.mask or type(gap) is not bool:
            raise ValueError("expected precisely the previously requested observations")
        t = number(self.schedule.rounds + 1)
        state = self.associations
        past = BLANK if gap else state.recent
        reasoning, promoted = self.rules.apply(mask, bits, t)
        direct, choice, scores = predict(state, past, mask, bits, reasoning.compatible)
        changed = learn(state, past, mask, bits)
        self.schedule.commit(plan)
        return Estimate(plan, bits, direct, choice, scores, changed, reasoning, promoted)

    def pack(self) -> dict[str, Any]:
        return dict(
            schedule=self.schedule.pack(),
            recent=[list(x) for x in self.associations.recent],
            counts=b64encode(self.associations.counts).decode("ascii"),
            tables=self.rules.pack(),
        )

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Self:
        book = Schedule.read(raw["schedule"])
        encoded = raw["counts"]
        if not isinstance(encoded, str) or len(encoded) != 4 * ((WIDTH + 2) // 3):
            raise ValueError("wrong counter size")
        counts = bytearray(b64decode(encoded, validate=True))
        if len(counts) != WIDTH:
            raise ValueError("wrong counter size")
        a, b, c = raw["recent"]
        stat = Attention(recent=(Recent.read(a), Recent.read(b), Recent.read(c)), counts=counts)
        validate_counts(book, stat)
        ledger: dict[int, int] = {}
        rules = Relations.read(raw["tables"], book.rounds, ledger)
        validate_rules(rules, book, ledger)
        if book.rounds in ledger and any(
            c.age != 1 or c.bit != ((ledger[book.rounds] >> i) & 1) for i, c in enumerate(stat.recent)
        ):
            raise ValueError("inconsistent joint tail")
        state = cls(book, stat, rules)
        if state.pack() != raw:
            raise ValueError("noncanonical joint record")
        return state
