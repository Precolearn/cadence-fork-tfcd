"""Identification by interventions. Only measured histories enter this module."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from .certificates import Array

DT = 0.1
STEPS = 40
MAX_LAG = 6
CHECK = 12
NOISE = 0.0001
MARGIN = 2 * NOISE + 1e-11
NAMES = ("storage", "drive", "leak", "lag")
TITLES = {
    "storage": ("質量", "電容"),
    "drive": ("推力增益", "驅動電流增益"),
    "leak": ("阻力係數", "電導"),
    "lag": ("輸入延遲", "輸入延遲"),
}


@dataclass(frozen=True, slots=True)
class Pattern:
    name: str
    drive: tuple[int, ...]
    known: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            len(self.drive) != STEPS
            or len(self.known) != STEPS
            or any(type(x) is not int or abs(x) > 1 for x in self.drive + self.known)
        ):
            raise ValueError("invalid test pattern")

    @property
    def effort(self) -> int:
        return sum(x * x for x in self.drive + self.known)

    def shifted(self, lag: int) -> Array:
        if type(lag) is not int or not 0 <= lag <= MAX_LAG:
            raise ValueError("unsupported lag")
        return np.asarray((0,) * lag + self.drive[: STEPS - lag], dtype=np.float64)


def _stimulus(name: str, text: str) -> Pattern:
    code = {"+": (1, 0), "-": (-1, 0), "A": (0, 1), "B": (0, -1), ".": (0, 0)}
    if len(text) > STEPS:
        raise ValueError("test too long")
    data = [code[k] for k in text.ljust(STEPS, ".")]
    return Pattern(name, tuple(x for x, _ in data), tuple(y for _, y in data))


PASSIVE = _stimulus("原驅動", "+" * 10 + "-" * 4 + "+" * 7 + "-" * 8 + "+" * 3)
MENU = (
    _stimulus("交替驅動", "+-+-" * 8),
    _stimulus("持續參考", "A" * 32),
    _stimulus("換向驅動", "+" * 16 + "-" * 16),
    _stimulus("換向參考", "A" * 16 + "B" * 16),
    _stimulus("交替參考", "AB" * 16),
    _stimulus("錯開輸入", "++++AAAA----BBBB" * 2),
    _stimulus("逐次交錯", "+B-A" * 8),
    _stimulus("先推後校", "+" * 16 + "B" * 16),
    _stimulus("先校後推", "A" * 16 + "+" * 16),
    _stimulus("同向接續", "++++AAAA" * 4),
    _stimulus("間歇校準", "AAAA.BBBB." * 4),
    _stimulus("短推長校", "+" * 6 + "A" * 26),
)
CHALLENGE = _stimulus("未見組合", "+++++AAA++--B+......----BA+++--AA.AA--")


@dataclass(frozen=True, slots=True)
class Reading:
    pattern: Pattern
    x: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            len(self.x) != STEPS + 1
            or any(not math.isfinite(v) or abs(v) > 100 for v in self.x)
            or abs(self.x[0]) > NOISE
        ):
            raise ValueError("expected one reset and 40 bounded measurements")


@dataclass(frozen=True, slots=True)
class Band:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.lo) or not math.isfinite(self.hi) or self.lo > self.hi:
            raise ValueError("invalid interval")

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def overlaps(self, other: Band) -> bool:
        return self.lo <= other.hi and other.lo <= self.hi

    def covers(self, x: float, eps: float = 0.0) -> bool:
        return self.lo - eps <= x <= self.hi + eps

    def times(self, other: Band) -> Band:
        candidates = [x * y for x, y in product((self.lo, self.hi), (other.lo, other.hi))]
        return Band(min(candidates), max(candidates))

    def ratio(self, other: Band) -> Band:
        if other.lo <= 0:
            raise ValueError("nonpositive denominator")
        return self.times(Band(1 / other.hi, 1 / other.lo))

    def plus(self, other: Band) -> Band:
        return Band(self.lo + other.lo, self.hi + other.hi)

    def scaled(self, x: float) -> Band:
        return self.times(Band(x, x))


@dataclass(frozen=True, slots=True)
class Estimate:
    storage: Band
    drive: Band
    leak: Band
    lag: int

    def __post_init__(self) -> None:
        if (
            min(self.storage.lo, self.drive.lo, self.leak.lo) <= 0
            or self.leak.hi * DT >= self.storage.lo
            or type(self.lag) is not int
            or not 0 <= self.lag <= MAX_LAG
        ):
            raise ValueError("unsupported dynamics")

    def parts(self) -> tuple[Band, Band, Band, Band]:
        return self.storage, self.drive, self.leak, Band(self.lag, self.lag)

    def pack(self) -> list[list[float]]:
        return [[v.lo, v.hi] for v in self.parts()]


@dataclass(frozen=True, slots=True)
class Identification:
    status: str
    delays: tuple[int, ...]
    rates: tuple[Band, ...]
    estimate: Estimate | None


def _matrix(samples: tuple[Reading, ...], lag: int, scale: bool) -> Array:
    x = np.concatenate([row.x[:-1] for row in samples])
    u = np.concatenate([row.pattern.shifted(lag) for row in samples])
    if not scale:
        return np.column_stack((-x, u))
    r = np.concatenate([row.pattern.known for row in samples])
    return np.column_stack((-x, u, r))


def _inverse(x: Array) -> tuple[Array, Array] | None:
    left, s, right = np.linalg.svd(x, full_matrices=False)
    if s[-1] <= 1e-8 * max(float(s[0]), 1.0):
        return None
    pinv = (right.T / s) @ left.T
    if np.max(np.abs(pinv @ x - np.eye(len(s)))) > 1e-10:
        return None
    return pinv, np.abs(pinv).sum(axis=1) * MARGIN + 1e-10


def identify(*records: Reading) -> Identification:
    if not 1 <= len(records) <= 2:
        raise ValueError("one or two trials required")
    has_scale = any(any(s.pattern.known) for s in records)
    y = np.concatenate([np.diff(s.x) for s in records])
    possible: dict[int, tuple[Band, ...]] = {}
    for lag in range(MAX_LAG + 1):
        x = _matrix(records, lag, has_scale)
        solved = _inverse(x)
        if solved is None:
            # A singular alternative cannot be eliminated by failure to estimate it.
            possible[lag] = ()
            continue
        left, error = solved
        fit = left @ y
        if np.any(np.abs(x @ fit - y) > MARGIN + np.abs(x) @ error):
            continue
        intervals = tuple(Band(float(a - b), float(a + b)) for a, b in zip(fit, error, strict=True))
        if intervals[0].lo >= 1 or any(item.hi <= 0 for item in intervals):
            continue
        possible[lag] = intervals
    options = tuple(possible)
    if len(options) != 1:
        return Identification("ambiguous" if options else "inconsistent", options, (), None)
    lag = options[0]
    rates = possible[lag]
    if not rates or rates[0].hi >= 1 or any(i.lo <= 0 for i in rates):
        return Identification("uncertain", options, rates, None)
    if not has_scale:
        return Identification("no_scale", options, rates, None)
    a, b, c = rates
    m = Band(DT, DT).ratio(c)
    loss = a.ratio(c)
    if loss.hi * DT >= m.lo:
        return Identification("uncertain", options, rates, None)
    return Identification("resolved", options, rates, Estimate(m, b.ratio(c), loss, lag))


def _simulate(a: float, b: float, c: float, lag: int, pattern: Pattern) -> tuple[float, ...]:
    past = [0.0]
    for u, r in zip(pattern.shifted(lag), pattern.known, strict=True):
        past.append((1.0 - a) * past[-1] + b * float(u) + c * r)
    return tuple(past)


def preference(first: Reading) -> tuple[float | None, ...]:
    """Minimise worst relative uncertainty in three hypothetical reference calibrations."""
    before = identify(first)
    if before.status != "no_scale":
        return (None,) * len(MENU)
    a, b = (v.mid for v in before.rates)
    lag = before.delays[0]
    scores: list[float | None] = []
    for pattern in MENU:
        costs = []
        for c in (0.025, 0.07, 0.16):
            expected = Reading(pattern, _simulate(a, b, c, lag, pattern))
            solved = _inverse(_matrix((first, expected), lag, True))
            if solved is None:
                break
            costs.append(float(np.max(solved[1] / np.array([a, b, c]))))
        scores.append(max(costs) if len(costs) == 3 else None)
    return tuple(scores)


def choose(first: Reading) -> int | None:
    scores = preference(first)
    return min(((v, i) for i, v in enumerate(scores) if v is not None), default=(math.inf, None))[1]


@dataclass(frozen=True, slots=True)
class Meaning:
    axis: str
    amount: Band

    def __post_init__(self) -> None:
        if self.axis not in NAMES or (
            self.axis != "lag" and (self.amount.lo <= 0 or self.amount.covers(1.0))
        ):
            raise ValueError("unclear meaning")
        if self.axis == "lag" and (
            self.amount.width or not self.amount.lo or int(self.amount.lo) != self.amount.lo
        ):
            raise ValueError("expected a nonzero lag change")


def interpret(before: Estimate | None, after: Estimate | None) -> Meaning | None:
    if before is None or after is None:
        return None
    diff = []
    for label, x, y in zip(NAMES, before.parts(), after.parts(), strict=True):
        if not x.overlaps(y):
            amount = y.plus(x.scaled(-1)) if label == "lag" else y.ratio(x)
            diff.append(Meaning(label, amount))
    return diff[0] if len(diff) == 1 else None


def transfer(base: Estimate | None, meanings: tuple[Meaning | None, ...]) -> Estimate | None:
    if base is None or not 1 <= len(meanings) <= 4:
        return None
    used = set()
    ranges = list(base.parts())
    for item in meanings:
        if item is None or item.axis in used:
            return None
        used.add(item.axis)
        j = NAMES.index(item.axis)
        ranges[j] = ranges[j].plus(item.amount) if j == 3 else ranges[j].times(item.amount)
    try:
        return Estimate(ranges[0], ranges[1], ranges[2], int(ranges[3].lo))
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class Prediction:
    pattern: Pattern
    central: tuple[float, ...]
    bounds: tuple[Band, ...]

    def first_dispute(self, observed: tuple[float, ...]) -> int | None:
        """A prefix cannot use the unobserved suffix to revoke an answer."""
        if not 1 <= len(observed) <= STEPS + 1 or any(
            not math.isfinite(x) or abs(x) > 100 for x in observed
        ):
            raise ValueError("invalid observation prefix")
        for i, x in enumerate(observed):
            if not self.bounds[i].covers(x, NOISE + 1e-9):
                return i
        return None


def forecast(spec: Estimate, pattern: Pattern = CHALLENGE) -> Prediction:
    retention = Band(1.0, 1.0).plus(spec.leak.ratio(spec.storage).scaled(-DT))
    drive = spec.drive.ratio(spec.storage).scaled(DT)
    scale = Band(DT, DT).ratio(spec.storage)
    bounds = [Band(0.0, 0.0)]
    for u, r in zip(pattern.shifted(spec.lag), pattern.known, strict=True):
        bounds.append(bounds[-1].times(retention).plus(drive.scaled(float(u))).plus(scale.scaled(r)))
    k = DT / spec.storage.mid
    trace = _simulate(k * spec.leak.mid, k * spec.drive.mid, k, spec.lag, pattern)
    return Prediction(pattern, trace, tuple(bounds))
