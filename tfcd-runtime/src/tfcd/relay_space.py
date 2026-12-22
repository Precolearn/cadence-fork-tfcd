"""Five simulated eight-state mechanisms, separate from the translation and probe policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from .play_space import INSTRUMENTS, Device
from .rhythm import number

KIND = (*INSTRUMENTS, "drum", "elbow")


@dataclass(slots=True)
class Rig:
    design: str
    _toy: Device

    @classmethod
    def make(cls, design: str, seed: int) -> Self:
        if design not in KIND:
            raise ValueError("unknown instrument")
        return cls(design, Device.create(design if design in INSTRUMENTS else "dial", seed))

    def sense(self) -> int:
        return self._toy.sense()

    def press(self, key: int) -> int:
        t = self._toy
        if self.design in INSTRUMENTS:
            return t.press(key)
        k = t._keys[number(key, 3)]
        if self.design == "drum":
            # A reversible step, a three-step jump, and a half revolution.
            t._where = (t._where + (1, -1, 3, 4)[k]) % 8
            return t.sense()
        if self.design == "elbow":
            # Four normal keys outside a single location, where two are exchanged.
            if t._where == 0 and k < 2:
                key = t._keys.index(1 - k)
            return t.press(key)
        raise ValueError("unknown instrument")
