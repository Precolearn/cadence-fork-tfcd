"""Hidden variation. The first two changes repeat the original fixture."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

from .recipes import integer
from .workrooms import Gate, Workroom, room


@lru_cache(maxsize=96)
def season(seed: int, place: str, change: int) -> Workroom:
    """Alternate with the base graph. Every third excursion varies a different gate."""
    integer(change)
    k = change // 2
    if not change % 2 or k % 3 != 2:
        return room(seed, place, change % 2)
    base = room(seed, place)
    other = room(seed, place, 1)
    # Never permute sensors, names or motor semantics. Find the five remaining
    # non-root roles, in formation order, without exporting that order.
    eligible = [
        i for i, slot in enumerate(base.lamps) if i >= 2 and base.wiring[slot] == other.wiring[slot]
    ]
    role = eligible[(k // 3) % len(eligible)]
    lamp = base.lamps[role]
    gates = list(base.wiring)
    old = gates[lamp]
    if len(old.inputs) == 2:
        gates[lamp] = Gate(old.inputs, not old.either)
    else:
        addition = next(i for i in base.lamps[:role] if i not in old.inputs)
        gates[lamp] = Gate((*old.inputs, addition))
    return replace(base, wiring=tuple(gates))
