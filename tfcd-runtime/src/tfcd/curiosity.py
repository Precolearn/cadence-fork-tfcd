"""Bounded exploration of a learned graph. Planning has no environment object."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .induction import Model, State
from .life import Mind
from .worlds import NAMES


@dataclass(frozen=True, slots=True)
class Survey:
    keys: list[int]
    path: list[State]
    new: int
    repeated: int


def coverage(model: Model) -> tuple[int, int]:
    return sum(map(len, model.cells)), sum(e.hits >= 2 for bank in model.cells for e in bank.values())


def select_world(mind: Mind) -> str:
    """Visit unseen domains first, then rotate by the age of actual experience."""

    def rank(name: str) -> tuple[int, int]:
        model = mind.models.get(name)
        return (0, 0) if model is None else (1, model.latest)

    return min(NAMES, key=rank)


def survey(mind: Mind, name: str, *, reserve: int = 0) -> Survey | None:
    """Plan once on a private count copy. No imagined edge enters the learned graph."""
    if type(reserve) is not int or not 0 <= reserve <= 16:
        raise ValueError("invalid goal reserve")
    if not mind.ready(name) or not reserve < mind.trial_budget <= 16:
        return None
    budget = mind.trial_budget - reserve
    m = mind.models[name]
    hits = [{x: e.hits for x, e in bank.items()} for bank in m.cells]
    path = [mind.position[name]]
    keys: list[int] = []
    new = repeated = 0
    while len(keys) < budget:
        # A shortest path to each reachable state plus one probe is sufficient.
        todo: deque[tuple[State, tuple[int, ...]]] = deque([(path[-1], ())])
        seen = {path[-1]}
        best: tuple[int, int, tuple[int, ...]] | None = None
        while todo:
            x, prefix = todo.popleft()
            for k in range(4):
                y = m.infer(x, k)
                if y == x:
                    continue
                trial = (*prefix, k)
                count = hits[k].get(x, 0)
                item = (count, len(trial), trial)
                if count < 2 and (best is None or item < best):
                    best = item
                if y not in seen and len(trial) + len(keys) < budget:
                    seen.add(y)
                    todo.append((y, trial))
        if best is None:
            break
        for key in best[2]:
            before = path[-1]
            n = hits[key].get(before, 0)
            new += int(n == 0)
            repeated += int(n == 1)
            hits[key][before] = n + 1
            keys.append(key)
            path.append(m.infer(before, key))
    return Survey(keys, path, new, repeated) if keys else None
