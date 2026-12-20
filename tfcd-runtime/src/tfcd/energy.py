"""Conservative cumulative energy bounds on a monotonic clock."""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from .trace import ensure


class Reading(NamedTuple):
    before_ns: int
    after_ns: int
    microjoules: int


@dataclass(frozen=True, slots=True)
class Counter:
    file: Path
    modulus_uj: int
    domain: str

    def poll(self) -> Reading:
        start = time.monotonic_ns()
        value = int(self.file.read_text(encoding="ascii").strip())
        end = time.monotonic_ns()
        ensure(0 <= value < self.modulus_uj, "energy outside counter range")
        return Reading(start, end, value)


@dataclass(frozen=True, slots=True)
class Limits:
    watts: int = 4096
    lag_ns: int = 10_000_000
    quantum_uj: int = 1000

    def __post_init__(self) -> None:
        if not (1 <= self.watts <= 10**6 and 0 <= self.lag_ns <= 10**9 and 1 <= self.quantum_uj <= 10**8):
            raise ValueError("invalid physical meter envelope")

    def upper(self, elapsed_ns: int) -> int:
        return (self.watts * (elapsed_ns + self.lag_ns) + 999) // 1000 + 3 * self.quantum_uj


@dataclass(frozen=True, slots=True)
class Interval:
    lower_uj: int
    upper_uj: int
    wraps: int
    readings: int
    outer: tuple[int, int]
    interior: tuple[int, int]

    def joules(self, triggers: int) -> tuple[float, float]:
        ensure(triggers > 0, "empty energy window")
        scale = triggers * 1_000_000
        return self.lower_uj / scale, self.upper_uj / scale


def increment(left: Reading, right: Reading, modulus: int, limits: Limits) -> tuple[int, bool]:
    ensure(
        0 < left.before_ns <= left.after_ns < right.before_ns <= right.after_ns,
        "nonmonotonic meter clock",
    )
    ensure(0 <= left.microjoules < modulus and 0 <= right.microjoules < modulus, "counter range")
    bound = limits.upper(right.after_ns - left.before_ns)
    ensure(bound < modulus, "possible multiple wraps")
    delta = (right.microjoules - left.microjoules) % modulus
    ensure(delta <= bound, "meter reset or implausible energy")
    return delta, right.microjoules < left.microjoules


def integrate(data: list[Reading], modulus: int, start: int, end: int, limits: Limits) -> Interval:
    """Assumes no resets and the recorded bounds for reporting lag, power and quantum."""
    ensure(0 < start < end and len(data) >= 4 and modulus > 0, "incomplete energy trace")
    total = [0]
    wraps = 0
    for left, right in pairwise(data):
        delta, wrap = increment(left, right, modulus, limits)
        total.append(total[-1] + delta)
        wraps += int(wrap)
    before = [i for i, r in enumerate(data) if r.after_ns <= start]
    inner = [i for i, r in enumerate(data) if start <= r.before_ns - limits.lag_ns and r.after_ns <= end]
    after = [i for i, r in enumerate(data) if end <= r.before_ns - limits.lag_ns]
    ensure(before and len(inner) >= 2 and after, "missing readings at window boundaries")
    tolerance = (wraps + 2) * limits.quantum_uj
    lo = total[inner[-1]] - total[inner[0]] - tolerance
    hi = total[after[0]] - total[before[-1]] + tolerance
    ensure(0 < lo <= hi, "no defensible positive energy interval")
    return Interval(lo, hi, wraps, len(data), (before[-1], after[0]), (inner[0], inner[-1]))


def ratio(calm: list[Interval], busy: list[Interval]) -> tuple[float, bool]:
    """Windows have identical trigger counts. Use worst bounds across runs."""
    ensure(len(busy) == len(calm) > 0, "unpaired windows")
    numerator = min(x.lower_uj for x in busy)
    denominator = max(x.upper_uj for x in calm)
    ensure(numerator > 0 and denominator > 0, "invalid energy bound")
    return numerator / denominator, numerator >= 10 * denominator
