"""Select a discriminating probe without ever asking for one of the four target reactions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .certificates import Array
from .second_look import SecondLook

Policies = tuple[tuple[int, ...], ...]
Pool = tuple[tuple[tuple[int, ...], int], ...]
Answers = tuple[int | None, ...]
PROBES = (0, 1, 2, 3)


def _agreed(pool: Pool) -> Answers:
    if not pool:
        return (None,) * 4
    return tuple(
        pool[0][0][j] if all(code[j] == pool[0][0][j] for code, _ in pool) else None for j in range(4, 8)
    )


def _filter(pool: Pool, i: int, value: int) -> Pool:
    return tuple(
        (code, remaining - int(code[i] != value))
        for code, remaining in pool
        if remaining or code[i] == value
    )


@lru_cache(maxsize=4096)
def _best(pool: Pool, available: tuple[int, ...], budget: int) -> tuple[int, int, int]:
    # Order is worst-case unresolved count, longest path, then question index. -1 is stop.
    missing = _agreed(pool).count(None)
    result = (missing, 0, -1)
    if not budget or not missing or not pool:
        return result
    for i in available:
        others = tuple(j for j in available if j != i)
        children = [
            _best(after, others, budget - 1) for value in (0, 1) if (after := _filter(pool, i, value))
        ]
        score = (max(child[0] for child in children), 1 + max(child[1] for child in children), i)
        result = min(score, result)
    return result


@dataclass(frozen=True, slots=True)
class Response:
    decisions: Answers
    history: tuple[tuple[int, int | None], ...]
    remaining: int


def narrow(
    policies: Policies,
    respond: Callable[[int], int | None],
    *,
    budget: int = 3,
    errors: int = 1,
    ordered: bool = False,
) -> Response:
    """Only ask about the first four columns. No default response on silence or contradiction."""
    if (
        type(budget) is not int
        or not 0 <= budget <= 3
        or type(errors) is not int
        or errors not in (0, 1)
        or type(ordered) is not bool
        or len(policies) > 8
        or any(
            len(row) != 8 or any(type(v) is not int or v not in (0, 1) for v in row) for row in policies
        )
    ):
        raise ValueError("invalid candidate table or question limit")
    pool = tuple((row, errors) for row in sorted({tuple(r) for r in policies}))
    available: tuple[int, ...] = PROBES
    history: list[tuple[int, int | None]] = []
    while pool and len(history) < budget and None in _agreed(pool):
        i = available[0] if ordered else _best(pool, available, budget - len(history))[2]
        if i < 0:
            break
        value = respond(i)
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ValueError("binary answer or silence required")
        history.append((i, value))
        if value is None:
            break
        pool = _filter(pool, i, value)
        available = tuple(j for j in available if j != i)
    return Response(_agreed(pool), tuple(history), len(pool))


def inquire(
    memory: SecondLook,
    examples: Array,
    goals: Array,
    ask: Callable[[Array], int | None],
    *,
    budget: int = 3,
    errors: int = 1,
) -> Response:
    """Use one snapshot per batch. The observer sees a copy of a selected example only."""
    data = np.asarray([examples, goals], dtype=np.float64)
    if (
        data.shape != (2, 4, 4)
        or not np.isfinite(data).all()
        or len(np.unique(data.reshape(8, 4), axis=0)) != 8
    ):
        raise ValueError("need four distinct probes and four different target commands")
    policies = memory.responses(data.reshape(8, 4))
    return narrow(policies, lambda j: ask(data[0, j].copy()), budget=budget, errors=errors)
