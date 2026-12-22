"""Fixed-budget measurement sessions. Simulators remain separate from the inverse model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .probes import (
    CHALLENGE,
    MENU,
    PASSIVE,
    Identification,
    Meaning,
    Prediction,
    Reading,
    choose,
    forecast,
    identify,
    interpret,
    transfer,
)
from .rig import WORDS, Pair, Rig

POLICIES = ("motor", "random", "reference", "active")


@dataclass(frozen=True, slots=True)
class Sample:
    first: Reading
    selected: int | None = None
    extra: Reading | None = None

    def __post_init__(self) -> None:
        k = self.selected
        if self.first.pattern != PASSIVE or ((k is None) != (self.extra is None)):
            raise ValueError("invalid probe sequence")
        if k is not None and (
            type(k) is not int
            or not 0 <= k < len(MENU)
            or self.extra is None
            or self.extra.pattern != MENU[k]
        ):
            raise ValueError("inconsistent probe")

    def solve(self) -> Identification:
        return identify(self.first, self.extra) if self.extra else identify(self.first)

    def save(self) -> list[Any]:
        return [list(self.first.x), self.selected, list(self.extra.x) if self.extra else None]

    @classmethod
    def read(cls, raw: object) -> Sample:
        if not isinstance(raw, list) or len(raw) != 3 or not isinstance(raw[0], list):
            raise ValueError("invalid observations")
        a, k, b = raw
        if any(type(v) is not float for v in a):
            raise ValueError("invalid first trial")
        first = Reading(PASSIVE, tuple(a))
        if b is None and k is None:
            return cls(first)
        if (
            type(k) is not int
            or not 0 <= k < len(MENU)
            or not isinstance(b, list)
            or any(type(v) is not float for v in b)
        ):
            raise ValueError("invalid second trial")
        return cls(first, k, Reading(MENU[k], tuple(b)))


def probe(rig: Rig, seed: int, case: int, mode: str, first: Reading | None = None) -> Sample:
    if mode not in POLICIES:
        raise ValueError("unknown probing policy")
    x = first if first is not None else rig.observe(PASSIVE, seed, 2 * case)
    index: int | None
    if mode == "active":
        index = choose(x)
    elif mode == "random":
        index = int(np.random.default_rng([seed, case, 5718]).integers(len(MENU)))
    else:
        index = 1 if mode == "reference" else 0
    if index is None:
        return Sample(x)
    return Sample(x, index, rig.observe(MENU[index], seed, 2 * case + 1))


@dataclass(frozen=True, slots=True)
class Vocabulary:
    base: Identification
    changed: tuple[Identification, ...]
    new_device: Identification

    def meaning(self, word: str) -> Meaning | None:
        if word not in WORDS:
            return None
        return interpret(self.base.estimate, self.changed[WORDS.index(word)].estimate)

    def predict(self, words: tuple[str, ...]) -> Prediction | None:
        result = transfer(self.new_device.estimate, tuple(self.meaning(w) for w in words))
        return forecast(result, CHALLENGE) if result else None


def lesson(pair: Pair, mode: str, previous: Sample | None = None) -> tuple[Sample, ...]:
    base = previous if previous is not None else probe(pair.cart, pair.seed, 0, mode)
    changed = tuple(probe(pair.source(w), pair.seed, i, mode) for i, w in enumerate(WORDS, 1))
    return (base, *changed, probe(pair.circuit, pair.seed, 5, mode))


def vocabulary(records: tuple[Sample, ...]) -> Vocabulary:
    if len(records) != 6:
        raise ValueError("expected base, four examples and one unlabelled target")
    results = tuple(v.solve() for v in records)
    return Vocabulary(results[0], results[1:5], results[-1])
