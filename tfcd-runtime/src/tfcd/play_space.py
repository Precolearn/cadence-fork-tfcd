"""Deterministic virtual controls. The explorer receives only the initial display and a callback."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Self

from .rhythm import number

INSTRUMENTS = {"dial": "轉盤", "lights": "燈組", "tank": "水槽"}


@dataclass(slots=True)
class Device:
    kind: str
    _where: int
    _keys: tuple[int, ...]
    _display: tuple[int, ...]

    @classmethod
    def create(cls, kind: str, seed: int) -> Self:
        if kind not in INSTRUMENTS:
            raise ValueError("unknown device")
        r = random.Random(number(seed))
        return cls(kind, r.randrange(8), tuple(r.sample(range(4), 4)), tuple(r.sample(range(8), 8)))

    def sense(self) -> int:
        return self._display[self._where]

    def press(self, key: int) -> int:
        x = self._where
        k = self._keys[number(key, 3)]
        if self.kind == "dial":
            self._where = (x + (1, -1, 2, -2)[k]) % 8
        elif self.kind == "lights":
            self._where = x ^ (1, 2, 4, 7)[k]
        elif self.kind == "tank":
            self._where = (min(7, x + 2), max(0, x - 1), min(7, 2 * x), x // 2)[k]
        else:
            raise ValueError("unknown device")
        return self.sense()

    def switch(self) -> None:
        self._keys = (*self._keys[1:], self._keys[0])

    def pack(self) -> list[Any]:
        return [self.kind, self._where, list(self._keys), list(self._display)]

    @classmethod
    def read(cls, data: list[Any]) -> Self:
        name, position, keys, screens = data
        if name not in INSTRUMENTS or len(keys) != 4 or len(screens) != 8:
            raise ValueError("unknown device")
        result = cls(
            name,
            number(position, 7),
            tuple(number(k, 3) for k in keys),
            tuple(number(v, 7) for v in screens),
        )
        if len(set(result._keys)) != 4 or len(set(result._display)) != 8 or result.pack() != data:
            raise ValueError("invalid device record")
        return result
