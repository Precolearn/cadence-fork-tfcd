"""Two explicitly simulated apparatuses. Only Reading leaves a measurement."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import mul

import numpy as np

from .probes import NAMES, NOISE, Pattern, Reading

WORDS = ("岫", "汐", "霖", "鈴")


@dataclass(frozen=True, slots=True)
class Rig:
    storage: float
    drive: float
    leak: float
    delay: int
    circuit: bool

    def apply(self, changes: tuple[Change, ...]) -> Rig:
        values = [self.storage, self.drive, self.leak]
        for i, key in enumerate(NAMES[:3]):
            values[i] *= reduce(mul, (v.amount for v in changes if v.axis == key), 1.0)
        return Rig(
            values[0],
            values[1],
            values[2],
            int(self.delay + sum(v.amount for v in changes if v.axis == "lag")),
            self.circuit,
        )

    def observe(
        self,
        pattern: Pattern,
        seed: int,
        case: int,
        *,
        noisy: bool = True,
        disturb_after: int | None = None,
    ) -> Reading:
        if disturb_after is not None and (
            type(disturb_after) is not int or not 0 <= disturb_after < len(pattern.known)
        ):
            raise ValueError("disturbance time")
        rng = np.random.default_rng([4521, seed, case])
        trace = [0.0]
        for t, pulse in enumerate(pattern.known):
            reference = float(pulse)
            if disturb_after is not None and t >= disturb_after:
                reference -= 0.65
            command = pattern.drive[t - self.delay] if t >= self.delay else 0
            if self.circuit:
                # Current source, shunt conductance and capacitor.
                current = self.drive * command + reference
                charge = self.storage * trace[-1]
                charge += 0.1 * (current - trace[-1] * self.leak)
                trace.append(charge / self.storage)
            else:
                applied = command * self.drive + reference
                acceleration = (applied - self.leak * trace[-1]) / self.storage
                trace.append(trace[-1] + acceleration * 0.1)
        if noisy:
            trace = [
                v + float(e) for v, e in zip(trace, rng.uniform(-NOISE, NOISE, len(trace)), strict=True)
            ]
        return Reading(pattern, tuple(trace))


@dataclass(frozen=True, slots=True)
class Change:
    axis: str
    amount: float


class Pair:
    """Hidden parameter and wiring choices. Kept outside identification and transfer."""

    def __init__(self, seed: int):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid apparatus")
        rng = np.random.default_rng([8642, seed])
        self.seed = seed
        self.cart = Rig(
            float(rng.uniform(0.9, 2.3)),
            float(rng.uniform(0.65, 1.65)),
            float(rng.uniform(0.5, 1.1)),
            int(rng.integers(0, 3)),
            False,
        )
        self.circuit = Rig(
            float(rng.uniform(1.1, 3.1)),
            float(rng.uniform(0.6, 1.8)),
            float(rng.uniform(0.35, 1.4)),
            int(rng.integers(0, 3)),
            True,
        )
        factors = [
            float(rng.uniform(1.4, 1.9)),
            float(rng.uniform(0.53, 0.72)),
            float(rng.uniform(1.45, 1.95)),
            float(rng.integers(1, 4)),
        ]
        indexes = rng.permutation(4)
        self.effects = {w: Change(NAMES[i], factors[i]) for w, i in zip(WORDS, indexes, strict=True)}

    def source(self, word: str) -> Rig:
        return self.cart.apply((self.effects[word],))

    def target(self, words: tuple[str, ...], swapped: bool) -> Rig:
        if swapped:
            words = tuple(WORDS[(WORDS.index(w) + 1) % len(WORDS)] for w in words)
        return self.circuit.apply(tuple(self.effects[w] for w in words))
