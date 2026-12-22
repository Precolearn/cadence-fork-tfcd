"""A small intervention simulator, kept outside the learner and planner.

A test input is a private copy. A successful bench test cannot create inventory.
Only the host calls sample after moving to the right station in a live run.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .induction import State
from .recipes import ALL, COUNT, MARKS, Flash, integer

ROOMS = {"track": "光學室", "tanks": "水庭", "gear": "聲音室"}
VOCAB = {
    "track": ("微光", "星點", "虹光", "月暈", "折光", "日輪", "光斑", "光束"),
    "tanks": ("露珠", "水紋", "潮汐", "湧泉", "浪花", "霧氣", "漩渦", "雨滴"),
    "gear": ("清音", "回聲", "鐘聲", "鼓點", "琴音", "和聲", "節拍", "長鳴"),
}
PADS: tuple[State, ...] = ((0, 1), (0, 3), (1, 4), (3, 4), (4, 3), (4, 1), (3, 0), (1, 0))


@dataclass(frozen=True, slots=True)
class Gate:
    inputs: tuple[int, ...]
    either: bool = False

    def works(self, state: int) -> bool:
        levels = [bool((1 << i) & state) for i in self.inputs]
        return any(levels) if self.either else all(levels)


def wiring(seed: int) -> tuple[Gate, ...]:
    """Generate a DAG. The learner is not given the topological order or fan-out."""
    rng = np.random.default_rng([661301, seed])
    result = [Gate(()), Gate(())]
    for k in range(2, COUNT):
        a, b = map(int, rng.choice(k, 2, replace=False))
        if k in (2, 4, 6, 7):
            a, b = k - 1, (a if a != k - 1 else b)
        degree = int(rng.integers(0, 5))
        result.append(Gate((a,)) if degree == 0 else Gate((a, b), degree >= 3))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Workroom:
    sites: tuple[State, ...]
    ports: tuple[Flash, ...]
    wiring: tuple[Gate, ...]
    lamps: tuple[int, ...]

    def sample(self, key: int, stock: int) -> Flash | None:
        integer(stock, ALL)
        integer(key, COUNT - 1)
        signal = self.ports[key]
        return signal if self.wiring[signal.lamp].works(stock) else None

    def operate(self, key: int, stock: int, position: State) -> Flash | None:
        if self.sites[integer(key, COUNT - 1)] != position:
            raise ValueError("not at station")
        if (stock >> self.ports[key].lamp) & 1:
            raise ValueError("lamp already lit")
        return self.sample(key, stock)


@lru_cache(maxsize=128)
def room(seed: int, place: str, revision: int = 0, *, independent: bool = False) -> Workroom:
    """A positive revision changes one gate. Pairs of revisions alternate two layouts."""
    integer(seed, 2**32 - 1)
    integer(revision)
    zone = tuple(ROOMS).index(place)
    rng = np.random.default_rng([90457, seed, zone])

    def shuffle() -> tuple[int, ...]:
        return tuple(map(int, rng.permutation(COUNT)))

    lamps, keys, words, sites = shuffle(), shuffle(), shuffle(), shuffle()
    base = wiring(seed if not independent else seed + 1_000_003)
    roles = tuple(map(int, np.random.default_rng([15991, seed]).permutation(COUNT)[: len(MARKS)]))
    labels = {lamps[k]: marker for k, marker in zip(roles, MARKS, strict=True)}
    visible = tuple(Flash(k, VOCAB[place][words[k]], labels.get(k, "")) for k in keys)
    slots = tuple(PADS[k] for k in sites)
    swap = int(rng.integers(2, COUNT))
    gates = [Gate(())] * COUNT
    for role, gate in enumerate(base):
        if revision % 2 and role == swap:
            if len(gate.inputs) == 1:
                a = gate.inputs[0]
                gate = Gate((a, (a + 1) % role))
            else:
                gate = Gate(gate.inputs, not gate.either)
        gates[lamps[role]] = Gate(tuple(lamps[q] for q in gate.inputs), gate.either)
    return Workroom(slots, visible, tuple(gates), lamps)
