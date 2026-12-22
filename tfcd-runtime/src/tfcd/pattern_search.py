"""Translate a learned pattern into a fresh sequence of keys in a learned transition graph."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from .induction import Model, State, point
from .pattern_book import Intent
from .patterns import ALPHABET, MAX, MIN, SHAPES, shape


class Route(NamedTuple):
    keys: tuple[int, ...]
    path: tuple[State, ...]

    @property
    def key(self) -> str:
        return shape(self.path)


class Search(NamedTuple):
    result: Route | None
    alternatives: int
    visits: int
    probes: int
    discarded: int


def suitable(intent: Intent, key: str | None = None) -> tuple[str, ...]:
    if not intent.ready:
        return ()
    return tuple(v for v in SHAPES if (key is None or v == key) and intent.judge(v) is True)


def search(
    model: Model,
    start: State,
    intent: Intent,
    *,
    limit: int = MAX - 1,
    done: frozenset[str] = frozenset(),
    required: str | None = None,
    avoid: State | None = None,
) -> Search:
    """New order first, then unlabelled order, shortest length and lexicographic key sequence."""
    start = point(start, model.size)
    if type(limit) is not int or not 0 <= limit <= 16 or not model.available():
        raise ValueError("a verified model and a bounded budget are required")
    if avoid is not None:
        avoid = point(avoid, model.size)
    valid = [s for s in suitable(intent, required) if len(s) - 1 <= limit]
    if not valid or avoid == start:
        return Search(None, len(valid), 0, 0, 0)
    buckets: dict[tuple[bool, bool, int], list[str]] = defaultdict(list)
    for s in valid:
        buckets[s in done, s in intent.taught, len(s)].append(s)
    transitions: dict[tuple[State, int], State] = {}
    visits = discarded = 0

    def seek(
        path: tuple[State, ...], keys: tuple[int, ...], s: str, length: int, allowed: set[str]
    ) -> Route | None:
        nonlocal visits, discarded
        if len(s) == length:
            return Route(keys, path)
        now = path[-1]
        for k in range(4):
            visits += 1
            if (now, k) not in transitions:
                transitions[now, k] = model.infer(now, k)
            y = transitions[now, k]
            if y in (now, avoid):
                discarded += 1
                continue
            symbol = s[path.index(y)] if y in path else ALPHABET[len(set(s))]
            tail = s + symbol
            if tail not in allowed:
                discarded += 1
                continue
            found = seek((*path, y), (*keys, k), tail, length, allowed)
            if found is not None:
                return found
        return None

    for group in sorted(buckets):
        length = group[2]
        allowed = {s[:j] for s in buckets[group] for j in range(2, length + 1)}
        result = seek((start,), (), "A", length, allowed)
        if result is not None:
            if len(result.path) < MIN or result.key not in buckets[group]:
                raise RuntimeError("invalid shape")
            return Search(result, len(valid), visits, len(transitions), discarded)
    return Search(None, len(valid), visits, len(transitions), discarded)
