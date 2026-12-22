"""External simulator for blind transfer. Only read() and tap() emit measurements."""

from __future__ import annotations

import numpy as np

from .certificates import Array

STATES = 48
KINDS = ("paired", "altered", "symmetric", "movie")


class Device:
    """Hidden state IDs exist solely in this simulator and the independent critic."""

    def __init__(self, seed: int, side: int, kind: str = "paired", *, noise: int = 4):
        if type(seed) is not int or not 0 <= seed < 2**32 or type(side) is not int or side not in (0, 1):
            raise ValueError("simulator seed or side")
        if kind not in KINDS or type(noise) is not int or not 0 <= noise <= 10:
            raise ValueError("unknown comparison")
        a = np.random.default_rng([882, seed]).permutation(STATES)
        rng = np.random.default_rng([123, seed, int(kind == "altered" and side == 1)])
        b = (
            np.roll(a[np.arange(STATES) * 7 % STATES], 2)
            if kind == "symmetric"
            else rng.permutation(STATES)
        )
        order = np.random.default_rng([729, seed, side])
        links = np.empty((STATES, 4), dtype=int)
        for i, cycle in enumerate((a, b)):
            links[cycle, 2 * i] = np.roll(cycle, 1)
            links[cycle, 2 * i + 1] = np.roll(cycle, -1)
        self.links = links[:, order.permutation(4)]
        self.values = order.uniform(0.03, 0.97, (STATES, 24))
        self.at = int(order.integers(0, STATES))
        self._noise = noise * 0.001
        self._movie = kind == "movie"
        self._rng = order

    def read(self) -> Array:
        return np.asarray(
            self.values[self.at] + self._rng.uniform(-self._noise, self._noise, 24), dtype=np.float64
        )

    def tap(self, key: int) -> Array:
        if type(key) is not int or not 0 <= key <= 4:
            raise ValueError("unknown input")
        if self._movie:
            self.at = int(self._rng.integers(0, STATES))
        elif key != 4:
            self.at = int(self.links[self.at, key])
        return self.read()


def teacher(seed: int, kind: str, source_observation: Array) -> Array:
    """External paired demonstration. No state index or key name leaves this code."""
    a, b = Device(seed, 0, kind), Device(seed, 1, kind)
    match = np.flatnonzero(np.max(np.abs(a.values - source_observation), axis=1) < 0.02)
    if len(match) != 1:
        raise ValueError("no corresponding demonstration")
    b.at = int(match[0])
    return b.read()
