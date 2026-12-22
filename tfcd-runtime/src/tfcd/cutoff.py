"""Three variability bits without keeping a second of raw vectors or computing unused features."""

from __future__ import annotations

from typing import Any

from .field import read_frame
from .movement import CHANNELS, SCALE, SECOND


class ActivityWindow:
    """Samples still have to pass validation after a positive bit is settled."""

    __slots__ = ("checked", "early", "last", "mask", "n", "sums")

    def __init__(self) -> None:
        self.last = -1
        self.checked = 0
        self.early = 0
        self.clear()

    def clear(self) -> None:
        self.sums = [(0, 0, 0, 0)] * 3
        self.mask = self.n = 0

    def append(self, row: dict[str, Any]) -> tuple[int | None, bool]:
        stamp, vectors, gap = read_frame(row, CHANNELS, self.last)
        if gap:
            self.clear()
        self.last = stamp
        self.n = n = self.n + 1
        # n * total squared deviations = n * sum squared norms - squared norm of sum.
        threshold = n * SECOND * SCALE * SCALE
        for i, (x, y, z) in enumerate(vectors):
            flag = 1 << i
            if self.mask & flag:
                continue
            u, v, w = round(x * SCALE), round(y * SCALE), round(z * SCALE)
            a, b, c, p = self.sums[i]
            a += u
            b += v
            c += w
            p += u * u + v * v + w * w
            self.sums[i] = a, b, c, p
            self.checked += 1
            if n * p - a * a - b * b - c * c >= threshold:
                self.mask |= flag
                if n != SECOND:
                    self.early += 1

        if n < SECOND:
            return None, gap
        result = self.mask
        self.clear()
        return result, gap
