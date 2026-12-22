"""Causal 100 Hz input adapter. Keep the first clock phase across missing observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .field import CHANNELS

TICK = 10_000_000
SKEW = 2_000_000
GROUP = 4
LIMIT = 156.0


@dataclass(frozen=True)
class Step:
    gap: bool
    frame: dict[str, Any] | None


class Resample:
    """No interpolation. The four input slots must be consecutive and entirely usable."""

    def __init__(self) -> None:
        self.origin = -1
        self.previous = -1
        self.totals = np.zeros((3, 3), dtype=np.float64)
        self.invalid = False
        self.in_gap = False

    def push(self, sample: dict[str, Any]) -> Step:
        if not isinstance(sample, dict) or set(sample) != {"at_ns", *CHANNELS}:
            raise ValueError("timestamp and three accelerometers required")
        stamp = sample["at_ns"]
        if type(stamp) is not int or not 0 <= stamp < 2**63:
            raise ValueError("expected nanoseconds")
        first = stamp if self.origin < 0 else self.origin
        slot = (stamp - first + TICK // 2) // TICK
        if slot <= self.previous or abs(stamp - first - slot * TICK) > SKEW:
            raise ValueError("expected a later 100 Hz slot within 2 ms of its target")
        valid = True
        values = np.empty((3, 3))
        for i, k in enumerate(CHANNELS):
            xyz = sample[k]
            if xyz is None:
                valid = False
                continue
            if not isinstance(xyz, list) or len(xyz) != 3:
                raise ValueError("expected three axes")
            for j, x in enumerate(xyz):
                if x is None:
                    valid = False
                elif type(x) not in (float, int) or not -LIMIT <= x <= LIMIT:
                    raise ValueError("invalid acceleration, use null for missing values")
                else:
                    values[i, j] = x
        discontinuity = slot != self.previous + 1
        gap = (discontinuity or not valid) and not self.in_gap
        self.origin = first
        self.previous = slot
        if slot % GROUP == 0:
            self.totals.fill(0)
            self.invalid = False
        elif discontinuity:
            self.invalid = True
        if not valid:
            self.invalid = True
        if discontinuity or self.invalid:
            self.in_gap = True
        if not self.invalid:
            self.totals += values
            if slot % GROUP == GROUP - 1:
                self.in_gap = False
                frame = dict(zip(CHANNELS, (self.totals / GROUP).tolist(), strict=True))
                frame["at_ns"] = stamp
                return Step(gap, frame)
        return Step(gap, None)
