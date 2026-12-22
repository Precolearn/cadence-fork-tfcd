"""Conservative cumulative energy bounds on a monotonic clock."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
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

    def watts(self, duration_ns: int) -> tuple[float, float]:
        ensure(duration_ns > 0, "empty energy window")
        return self.lower_uj * 1000 / duration_ns, self.upper_uj * 1000 / duration_ns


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


def integrate(data: Iterable[Reading], modulus: int, start: int, end: int, limits: Limits) -> Interval:
    """Assumes no resets and the recorded bounds for reporting lag, power and quantum."""
    ensure(0 < start < end and modulus > 0, "incomplete energy trace")
    # Only keep the two outer and two inner prefix sums. Also used for 8 h streams.
    total = wraps = count = 0
    left = None
    first = last = before = after = (-1, 0)
    for i, r in enumerate(data):
        count = i + 1
        if left is not None:
            delta, wrap = increment(left, r, modulus, limits)
            total += delta
            wraps += int(wrap)
        left = r
        if r.after_ns <= start:
            before = i, total
        if start <= r.before_ns - limits.lag_ns and r.after_ns <= end:
            if first[0] < 0:
                first = i, total
            last = i, total
        if end <= r.before_ns - limits.lag_ns and after[0] < 0:
            after = i, total
    ensure(count >= 4, "incomplete energy trace")
    ensure(
        before[0] >= 0 and first[0] >= 0 and last[0] > first[0] and after[0] >= 0,
        "missing readings at window boundaries",
    )
    tolerance = (wraps + 2) * limits.quantum_uj
    lo = last[1] - first[1] - tolerance
    hi = after[1] - before[1] + tolerance
    ensure(0 < lo <= hi, "no defensible positive energy interval")
    return Interval(lo, hi, wraps, count, (before[0], after[0]), (first[0], last[0]))


def ratio(calm: list[Interval], busy: list[Interval]) -> tuple[float, bool]:
    """Windows have identical trigger counts. Use worst bounds across runs."""
    ensure(len(busy) == len(calm) > 0, "unpaired windows")
    numerator = min(x.lower_uj for x in busy)
    denominator = max(x.upper_uj for x in calm)
    ensure(numerator > 0 and denominator > 0, "invalid energy bound")
    return numerator / denominator, numerator >= 10 * denominator
