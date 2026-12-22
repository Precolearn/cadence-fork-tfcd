"""Three bounded simulators. This module is the evaluator/environment, never the planner."""

from __future__ import annotations

import numpy as np

from .certificates import Array
from .induction import State, point

NAMES = {"track": "環形軌道", "tanks": "雙槽水位", "gear": "分段傳動"}
SIZE = 5


class Plant:
    """A fresh permutation of the four keys per environment. Key 4 is no stimulus."""

    def __init__(self, name: str, seed: int, *, reverse: bool = False, size: int = SIZE):
        if name not in NAMES:
            raise ValueError("unknown world")
        self.name = name
        self.seed = seed
        if type(size) is not int or not 5 <= size <= 8:
            raise ValueError("sensor range")
        self.size = size
        self.reverse = reverse
        rng = np.random.default_rng([seed, tuple(NAMES).index(name), 110920])
        self._keys = rng.permutation(4)
        self._code: Array = rng.uniform(0.02, 0.98, size=(size, size, 24))

    def sense(self, x: State) -> Array:
        return np.array(self._code[point(x, self.size)], dtype=np.float64, copy=True)

    def transition(self, x: State, key: int) -> State:
        u, v = point(x, self.size)
        if key == 4:
            return x
        if type(key) is not int or not 0 <= key < 4:
            raise ValueError("unknown key")
        control = int(self._keys[key])
        sign = -1 if control % 2 else 1
        if self.reverse:
            sign = -sign
        if control < 2:
            u += -sign if self.name == "gear" and v >= 2 else sign
        else:
            v += sign
        if self.name == "tanks":
            return min(self.size - 1, max(0, u)), min(self.size - 1, max(0, v))
        return u % self.size, v % self.size

    def caption(self, x: State, y: State) -> tuple[str, ...]:
        if self.name != "track":
            return ()
        # Sparse demonstrations. No key is named, and wrapped outcomes are not captioned.
        return {
            (1, 0): ("右", "right", "增加第一軸"),
            (-1, 0): ("左", "left", "減少第一軸"),
            (0, 1): ("上", "up", "增加第二軸"),
            (0, -1): ("下", "down", "減少第二軸"),
        }.get((y[0] - x[0], y[1] - x[1]), ())
