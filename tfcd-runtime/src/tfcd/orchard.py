"""The food simulator, independent of the forager and its learned programs."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .comparisons import Card, Pair, amplitude, card
from .grounding import clips
from .induction import State
from .probes import STEPS, Pattern
from .rig import Pair as Machines

WORLDS = ("track", "gear", "tanks")
SOURCES = {"track": "穿戴加速度", "gear": "模擬滑車", "tanks": "模擬電路"}
UNITS = {"track": "m/s²", "gear": "m/s", "tanks": "V"}
INTERVAL = 16
RULES = (
    "全距大",
    "路程長",
    "頭尾距離大",
    "上升次數多",
    "最高點高",
    "最大單步差小",
    "離中位數總距離小",
    "末值減初值小",
)


def payoff(x: Card, kind: int) -> int:
    if kind == 0:
        return max(x) - min(x)
    if kind == 1:
        return sum(abs(a - b) for a, b in itertools.pairwise(x))
    if kind == 2:
        return abs(x[-1] - x[0])
    if kind == 3:
        return sum(a < b for a, b in itertools.pairwise(x))
    if kind == 4:
        return max(x)
    if kind == 5:
        return -max(abs(a - b) for a, b in itertools.pairwise(x))
    if kind == 6:
        center = sorted(x)[(len(x) - 1) // 2]
        return -sum(abs(a - center) for a in x)
    if kind == 7:
        return x[0] - x[-1]
    raise ValueError("unknown food condition")


def reward(kind: int, p: Pair, side: int) -> int:
    if side not in (1, 2):
        raise ValueError("unknown station")
    a, b = payoff(p.left, kind), payoff(p.right, kind)
    if a == b:
        return 4
    return 10 if (a > b) == (side == 1) else 0


@lru_cache(maxsize=1)
def wear() -> tuple[tuple[Card, ...], tuple[Card, ...]]:
    x, _ = clips()
    # The tail of the independent clip partition is never offered for eating.
    values = tuple(amplitude(part) for window in x for spot in window for part in np.split(spot, 5))
    return values[:225], values[225:]


def room(turn: int) -> str:
    return WORLDS[(turn // INTERVAL) % len(WORLDS)]


def condition(seed: int, turn: int, shift: int = 0) -> int:
    order = np.random.default_rng([859, seed]).permutation(len(RULES))
    segment = turn // (48 + (seed % 11)) + shift
    return int(order[0 if segment % 2 == 0 else (1 + (segment // 2) % 7)])


def sample(seed: int, turn: int, location: str, *, held: bool = False) -> tuple[Pair, ...]:
    """One private stream for scoring and a separate stream of four available offers."""
    rng = np.random.default_rng([31983, seed, turn, int(held)])
    count = 2 if held else 8
    if location == "track":
        signals = wear()[int(held)]
        cards = [signals[j] for j in rng.choice(len(signals), size=count, replace=False)]
    else:
        env = Machines(seed)
        rig = env.cart if location == "gear" else env.circuit
        cards = []
        for i in range(count):
            drive, known = rng.integers(-1, 2, size=(2, STEPS)).tolist()
            pat = Pattern("補給", tuple(drive), tuple(known))
            x = rig.observe(pat, seed, turn * 16 + 2 * i + int(held))
            cards.append(card([round(v * 1000) for v in x.x]))
    return tuple(Pair(a, b) for a, b in zip(cards[::2], cards[1::2], strict=True))


@dataclass(frozen=True)
class Site:
    goal: State
    keys: tuple[int, ...]
    path: tuple[State, ...]
