"""Challenge a provisional transition table with unannounced checks in a simulator.

Choose the cells without replacement before route optimisation. A failed or
over-budget attempt never counts as checking every selected cell.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
from math import comb
from random import Random, SystemRandom
from typing import NamedTuple

from .correspondence import Belief, translate
from .play import BUDGET, CAPACITY, Keys, Map, Press
from .relay import Contact, Search
from .rhythm import number

MAX_DRAW = 6


def miss_bound(population: int, errors: int, size: int) -> Fraction:
    """Chance of drawing no bad cells for a fixed error set. No budget conditioning."""
    number(population, CAPACITY)
    number(errors, population)
    number(size, population)
    return Fraction(comb(population - errors, size), comb(population, size))


def draw(pool: Keys, size: int, rng: Random | None = None) -> Keys:
    if not number(size, MAX_DRAW) or not pool or len(set(pool)) != len(pool):
        raise ValueError("empty or malformed draw")
    for cell in pool:
        number(cell, CAPACITY - 1)
    # Prefixes of the same random permutation give paired draws at different sizes.
    return tuple((rng or SystemRandom()).sample(pool, min(MAX_DRAW, len(pool)))[:size])


def shortest(model: Keys, at: int, targets: Keys) -> Keys | None:
    """BFS over (display, set of remaining cell IDs), ties by button sequence."""
    number(at, 7)
    if len(model) != CAPACITY or not 1 <= len(targets) <= MAX_DRAW or len(set(targets)) != len(targets):
        raise ValueError("bad projected graph or sample")
    for y in model:
        number(y, 7)
    todo = sum(1 << number(i, CAPACITY - 1) for i in targets)
    queue: deque[tuple[int, int, Keys]] = deque([(at, todo, ())])
    seen = {(at, todo)}
    while queue:
        x, remaining, path = queue.popleft()
        for key in range(4):
            i = 4 * x + key
            y = model[i]
            left = remaining & ~(1 << i)
            if not left:
                return (*path, key)
            if (y, left) not in seen:
                seen.add((y, left))
                queue.append((y, left, (*path, key)))
    return None


class Forecast(NamedTuple):
    at: int
    model: Keys
    pool: Keys

    @classmethod
    def from_belief(cls, b: Belief) -> Forecast:
        pool = tuple(i for i, v in enumerate(b.evidence) if v is None)
        if not b.count or not pool:
            raise ValueError("no pending predictions")
        return cls(b.at, tuple(number(v, 7) for v in b.projection()), pool)

    def run(self, buttons: Keys, press: Press, limit: int) -> tuple[Contact, ...]:
        """Run one bounded challenge, comparing every move including travel."""
        if len(buttons) > number(limit, BUDGET):
            raise ValueError("over budget")
        for k in buttons:
            number(k, 3)
        fresh = set(self.pool)
        x = self.at
        result = []
        for k in buttons:
            i = 4 * x + k
            actual = number(press(k), 7)
            step = Contact(x, k, "inferred" if i in fresh else "observed", self.model[i], actual)
            result.append(step)
            if step.surprise:
                break
            x = actual
            fresh.discard(i)
        return tuple(result)


class Inspection(NamedTuple):
    available: int
    sample: Keys
    needed: int | None
    outcome: Search

    @property
    def checked(self) -> Keys:
        return tuple(4 * c.origin + c.key for c in self.outcome.contacts if c.source == "inferred")

    @property
    def covered(self) -> Keys:
        visited = set(self.checked)
        return tuple(i for i in self.sample if i in visited)


def challenge(b: Belief, press: Press, size: int, limit: int, *, rng: Random | None = None) -> Inspection:
    """The caller binds the live simulator to b. There is no actuator or exclusion mode."""
    number(limit, BUDGET)
    forecast = Forecast.from_belief(b)
    targets = draw(forecast.pool, size, rng)
    route = shortest(forecast.model, b.at, targets)
    cost = len(route) if route else None
    m = len(forecast.pool)
    if not route or len(route) > limit:
        return Inspection(m, targets, cost, Search((), "inconclusive", b))
    visits = forecast.run(route, press, limit)
    last = visits[-1]
    cells = list(b.evidence)
    for step in visits:
        cells[4 * step.origin + step.key] = step.observed
    reason = "rejected" if last.surprise else "checked"
    if last.surprise and last.source == "observed":
        # A changed known result breaks the static-table premise. Forget the stale prefix.
        cells = [None] * CAPACITY
        cells[4 * last.origin + last.key] = last.observed
        reason = "changed"
    updated = translate(b.bank, Map(last.observed, cells))
    result = Inspection(m, targets, cost, Search(visits, reason, updated))
    if reason == "checked" and set(result.covered) != set(targets):
        raise ValueError("unfinished tour")
    return result
