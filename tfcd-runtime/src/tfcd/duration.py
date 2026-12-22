"""Discrete time-to-change forecasts, with a small decision tree selected from earlier episodes.

Only an uninterrupted pair of confirmed events has an observed end. A cut
contributes survival through the last known reading and no terminal event.
Intervals are measured in complete acquisition ticks, not wall time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, NamedTuple

from .rhythm import number

BITS = 12
UNIT = 1 << BITS
BINS = (2, 3, 4, 8, 16, 32, 64, 128)
NONE = 8
WINDOW = 256
PERIOD = 16
KEEP = WINDOW + PERIOD - 1
DEPTH = 3
MIN_SIDE = 8
FEATURES = (
    "軀幹活動",
    "手臂活動",
    "腿部活動",
    "至少兩處活動",
    "三處同時活動",
    "三處皆靜",
    "軀幹剛改變",
    "手臂剛改變",
    "腿部剛改變",
    "剛回到前兩次的狀態",
    "上次間隔至多四格",
    "上次間隔至少十六格",
    "分段後首次確認",
)
Vector = tuple[int, ...]


class Cue(NamedTuple):
    mask: int
    previous: int = NONE
    earlier: int = NONE
    elapsed: int = 0

    def check(self) -> None:
        number(self.mask, 7)
        number(self.previous, NONE)
        number(self.earlier, NONE)
        number(self.elapsed)
        if self.previous == NONE:
            if self.earlier != NONE or self.elapsed != 0:
                raise ValueError("prior episode crosses a boundary")
        elif self.previous in (self.mask, self.earlier) or self.elapsed < 2:
            raise ValueError("impossible confirmed change")

    def successor(self, mask: int, elapsed: int) -> Cue:
        return Cue(mask, self.mask, self.previous, elapsed)

    def bits(self) -> int:
        self.check()
        m = self.mask
        first = self.previous == NONE
        changed = 0 if first else (self.previous ^ m)
        return (
            m
            | (int(m.bit_count() >= 2) << 3)
            | (int(m == 7) << 4)
            | (int(m == 0) << 5)
            | (changed << 6)
            | (int(m == self.earlier) << 9)
            | (int(2 <= self.elapsed <= 4) << 10)
            | (int(self.elapsed >= 16) << 11)
            | (int(first) << 12)
        )


def bucket(k: int) -> int:
    # Time one is impossible under the two-sample debounce.
    if k < 2:
        raise ValueError("no risk before the second tick")
    return k - 2 if k < 4 else min(7, k.bit_length() - 1)


def exposure(stop: int) -> Vector:
    return tuple(max(0, min(stop + 1, b) - a) for a, b in zip(BINS, (*BINS[1:], stop + 1), strict=True))


@dataclass(frozen=True, slots=True)
class Interval:
    cue: Cue
    length: int
    changed: bool
    group: int = field(init=False)
    risk: Vector = field(init=False)
    end: int = field(init=False)

    def __post_init__(self) -> None:
        if type(self.changed) is not bool or number(self.length) < 2 * int(self.changed):
            raise ValueError("invalid stop")
        object.__setattr__(self, "group", self.cue.bits())
        object.__setattr__(self, "risk", exposure(self.length))
        object.__setattr__(self, "end", bucket(self.length) if self.changed else -1)

    def pack(self) -> list[Any]:
        return [*self.cue, self.length, self.changed]


class Counts(NamedTuple):
    risk: Vector
    hits: Vector

    def uniform(self) -> int:
        return quantize(UNIT * (sum(self.hits) + 1), sum(self.risk) + 16)

    def rates(self, prior: Vector = (), strength: int = 12) -> Vector:
        if not prior:
            prior = (self.uniform(),) * len(BINS)
        return tuple(
            quantize(h * UNIT + strength * p, n + strength)
            for n, h, p in zip(self.risk, self.hits, prior, strict=True)
        )

    def error(self, rates: Vector) -> int:
        return sum(
            (n - h) * p * p + h * (UNIT - p) ** 2
            for n, h, p in zip(self.risk, self.hits, rates, strict=True)
        )


def quantize(top: int, bottom: int) -> int:
    return max(1, min(UNIT - 1, (2 * top + bottom) // (2 * bottom)))


Cases = tuple[Interval, ...]


def count(rows: Cases) -> Counts:
    risk = [0] * len(BINS)
    hits = [0] * len(BINS)
    for item in rows:
        for j, v in enumerate(item.risk):
            risk[j] += v
        if item.end >= 0:
            hits[item.end] += 1
    return Counts(tuple(risk), tuple(hits))


def partition(rows: Cases, test: int) -> tuple[Cases, Cases]:
    a: list[Interval] = []
    b: list[Interval] = []
    flag = 1 << test
    for s in rows:
        (b if s.group & flag else a).append(s)
    return tuple(a), tuple(b)


class Branch(NamedTuple):
    test: int
    train: int
    gain: int
    support: int
    negative: Branch | None
    positive: Branch | None


def shape(tree: Branch | None) -> list[Any]:
    return [] if tree is None else [tree.test, shape(tree.negative), shape(tree.positive)]


def gates(tree: Branch | None, parent: tuple[int, ...] = ()) -> set[tuple[int, ...]]:
    if tree is None:
        return set()
    here = (*parent, tree.test)
    return {here} | gates(tree.negative, (*here, 0)) | gates(tree.positive, (*here, 1))


def grow(train: Cases, later: Cases, prior: Vector = (), level: int = 0) -> Branch | None:
    """Choose one split on the old prefix. Only that split sees the later verification block."""
    if level >= DEPTH or len(train) < 2 * MIN_SIDE or len(later) < 4:
        return None
    root = count(train)
    base = root.rates(prior)
    original = root.error(base)
    best = None
    benefit = 0
    # A count contrast against one side avoids looking at a validation output twice.
    for test in range(len(FEATURES)):
        a, b = partition(train, test)
        if min(len(a), len(b)) < MIN_SIDE:
            continue
        left = count(a)
        right = count(b)
        if min(sum(left.hits), sum(right.hits)) < 4:
            continue
        pa, pb = left.rates(base), right.rates(base)
        delta = original - left.error(pa) - right.error(pb)
        if delta > benefit:
            best = (test, a, b, pa, pb)
            benefit = delta
    if best is None:
        return None
    test, a, b, pa, pb = best
    va, vb = partition(later, test)
    if min(len(va), len(vb)) < 2:
        return None
    ca, cb = count(va), count(vb)
    gain = ca.error(base) + cb.error(base) - ca.error(pa) - cb.error(pb)
    if gain <= 0:
        return None
    return Branch(
        test, benefit, gain, len(later), grow(a, va, base, level + 1), grow(b, vb, base, level + 1)
    )


def selection(history: Cases, rounds: int) -> Branch | None:
    offset = rounds % PERIOD
    rows = (history[:-offset] if offset else history)[-WINDOW:]
    if len(rows) < 32:
        return None
    pivot = 3 * len(rows) // 4
    return grow(rows[:pivot], rows[pivot:])


class Forecast(NamedTuple):
    cue: Cue
    path: tuple[tuple[int, bool], ...]
    counts: Counts
    local: Counts
    exact: Counts
    basic: Vector
    branch: Vector
    conditional: Vector

    def chance(self, age: int, horizon: int = 1) -> int:
        """Conditional chance of a confirmation within the next ticks, in parts per UNIT."""
        number(age)
        if not number(horizon, 512):
            raise ValueError("positive forecast horizon required")
        survive = UNIT
        # Use a single rounded fraction after the product, even for rare states.
        for t in range(max(age + 1, 2), age + horizon + 1):
            survive *= UNIT - self.conditional[bucket(t)]
        power = horizon - int(age == 0)
        denom = 1 << (power * BITS)
        return UNIT - (survive + denom // 2) // denom

    def median(self, age: int) -> int | None:
        number(age)
        if self.chance(age, 512) < UNIT // 2:
            return None
        lo, hi = 1, 512
        while lo < hi:
            middle = (lo + hi) // 2
            if self.chance(age, middle) < UNIT // 2:
                lo = middle + 1
            else:
                hi = middle
        return lo


def forecast(rows: Cases, tree: Branch | None, cue: Cue) -> Forecast:
    active = rows[-WINDOW:]
    stats = count(active)
    exact = count(tuple(row for row in active if row.cue.mask == cue.mask))
    common = stats.rates()
    path = []
    local = stats
    rates = common
    bits = cue.bits()
    while tree:
        yes = bool(bits & (1 << tree.test))
        path.append((tree.test, yes))
        active = partition(active, tree.test)[int(yes)]
        if not active:
            # A selected group may expire before the next rebuild.
            path.pop()
            break
        local = count(active)
        rates = local.rates(rates)
        tree = tree.positive if yes else tree.negative
    # Re-use the current state's observations, with a regularizer based on
    # the selected branch. These are nested counts, not independent samples.
    return Forecast(cue, tuple(path), stats, local, exact, common, rates, exact.rates(rates))


class Metrics(NamedTuple):
    at_risk: int = 0
    seen: int = 0
    errors: Vector = (0, 0, 0, 0, 0)

    def add(self, item: Interval, prior: Forecast) -> Metrics:
        if item.cue != prior.cue:
            raise ValueError("wrong pending distribution")
        results = Counts(item.risk, tuple(int(b == item.end) for b in range(len(BINS))))
        losses = tuple(
            a + results.error(v) for a, v in zip(self.errors, alternatives(prior), strict=True)
        )
        return Metrics(self.at_risk + sum(item.risk), self.seen + int(item.changed), losses)

    def pack(self) -> list[Any]:
        return [self.at_risk, self.seen, list(self.errors)]


def alternatives(p: Forecast) -> tuple[Vector, ...]:
    return ((p.counts.uniform(),) * len(BINS), p.basic, p.exact.rates(p.basic), p.branch, p.conditional)


@dataclass(frozen=True, slots=True)
class Table:
    history: Cases = ()
    rounds: int = 0
    metrics: Metrics = field(default_factory=Metrics)
    added: int = 0
    retired: int = 0
    tree: Branch | None = None

    def predict(self, cue: Cue) -> Forecast:
        return forecast(self.history, self.tree, cue)

    def learn(self, sample: Interval, prior: Forecast) -> Table:
        seq = (*self.history[1 - KEEP :], sample)
        n = number(self.rounds + 1)
        tree = self.tree
        added, retired = self.added, self.retired
        if n % PERIOD == 0:
            tree = selection(seq, n)
            old, new = gates(self.tree), gates(tree)
            added += len(new - old)
            retired += len(old - new)
        return Table(seq, n, self.metrics.add(sample, prior), added, retired, tree)

    def pack(self) -> list[Any]:
        return [
            self.rounds,
            self.metrics.pack(),
            self.added,
            self.retired,
            [s.pack() for s in self.history],
        ]

    @classmethod
    def read(cls, raw: list[Any], ticks: int) -> Table:
        if not isinstance(raw, list) or len(raw) != 5:
            raise ValueError("invalid timing table")
        n, score, added, retired, rows = raw
        if (
            not isinstance(rows, list)
            or len(rows) != min(number(n, ticks), KEEP)
            or any(not isinstance(r, list) or len(r) != 6 for r in rows)
            or not isinstance(score, list)
            or len(score) != 3
        ):
            raise ValueError("wrong number of intervals")
        history = tuple(Interval(Cue(*r[:4]), *r[4:]) for r in rows)
        if (n <= KEEP and history and history[0].cue.previous != NONE) or any(
            r.cue.elapsed > ticks for r in history
        ):
            raise ValueError("preceding event outside recording")
        for a, b in pairwise(history):
            if not follows(a, b.cue):
                raise ValueError("inconsistent episode features")
        current = selection(history, n)
        if number(added, 7 * (n // PERIOD)) - number(retired, added) != len(gates(current)):
            raise ValueError("wrong tree budget")
        future, seen, loss = score
        observed = number(seen, min(n, number(future, ticks)))
        logged = sum(int(t.changed) for t in history)
        risk = sum(sum(t.risk) for t in history)
        if not (
            0 <= observed - logged <= n - len(history)
            and observed - logged <= future - risk
            and isinstance(loss, list)
            and len(loss) == 5
            and all(future <= number(v, future * (UNIT - 1) ** 2) for v in loss)
        ):
            raise ValueError("invalid rolling loss")
        brief = Metrics(future, seen, tuple(loss))
        result = cls(history, n, brief, added, retired, current)
        if n <= KEEP:
            # At this horizon every fit and every score can still be re-executed.
            start = cls()
            for sample in history:
                start = start.learn(sample, start.predict(sample.cue))
            if result != start:
                raise ValueError("invalid fitted condition")
        return result


def follows(a: Interval, cue: Cue) -> bool:
    expected = a.cue.successor(cue.mask, a.length) if a.changed else Cue(cue.mask)
    return expected == cue
