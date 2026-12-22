"""Integrate past irregular samples up to a completed 50 ms bin, never past the last observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .certificates import Array

BIN_NS: Final = 50_000_000
GAP_NS: Final = 2 * BIN_NS
COUNT: Final = 128


@dataclass(frozen=True, slots=True)
class TimeWindow:
    frame: Array
    stop_ns: int
    available_ns: int
    stream: int


class ClockGrid:
    """Causal piecewise linear interpolation, with a single fixed-width integration buffer."""

    def __init__(self) -> None:
        self.stream = 0
        self.last = -1
        self.edge = 0
        self.n = 0
        self.discarded = 0
        self._area = np.zeros(3)
        self._point = np.zeros(3)
        self._window = np.zeros((COUNT, 3))

    def push(self, sample: Array, stamp: int) -> TimeWindow | None:
        point = np.asarray(sample, dtype=np.float64)
        if (
            point.shape != (3,)
            or not np.all(np.abs(point) <= 16)
            or type(stamp) is not int
            or not self.last < stamp < 2**63
        ):
            raise ValueError("need an increasing timestamp and bounded acceleration")
        if self.last < 0 or stamp - self.last > GAP_NS:
            self.stream += int(self.last >= 0)
            self.discarded += self.n
            self.edge = stamp + BIN_NS
            self._area.fill(0)
            self.n = 0
            self.last = stamp
            self._point[:] = point
            return None
        result = None
        begin = self.last
        start_point = self._point
        # A permissible interval closes at most two bins, hence at most one window.
        while self.edge <= stamp:
            ratio = (self.edge - self.last) / (stamp - self.last)
            y = self._point + (point - self._point) * ratio
            self._area += (y + start_point) * ((self.edge - begin) / (2 * BIN_NS))
            self._window[self.n] = self._area
            self.n += 1
            if self.n == COUNT:
                result = TimeWindow(self._window.copy(), self.edge, stamp, self.stream)
                self.n = 0
            self._area.fill(0)
            begin = self.edge
            start_point = y
            self.edge += BIN_NS
        self._area += (start_point + point) * ((stamp - begin) / (2 * BIN_NS))
        self._point[:] = point
        self.last = stamp
        return result
