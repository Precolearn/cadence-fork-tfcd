"""Continuous routes for borrowed phrases. Plan on observations, never on Device internals."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from .living import Life, Trial
from .patterns import ALPHABET, POSITIONS
from .play import BUDGET, CAPACITY, Goal, Keys, Map, Path


class Itinerary(NamedTuple):
    words: tuple[str, ...]
    avoid: int | None
    decision: str
    path: Path | None = None
    approach: int = 0

    @property
    def cost(self) -> int:
        return sum(len(s) - 1 for s in self.words)

    def sections(self) -> tuple[tuple[Goal, Path], ...]:
        if self.decision != "ready" or self.path is None:
            return ()
        steps = self.path
        parts = []
        i = 0
        for index in range(0, len(self.words), 2):
            g = Goal(self.words[index : index + 2], self.avoid)
            end = i + g.cost + (0 if i else self.approach)
            parts.append((g, Path(steps.keys[i:end], steps.states[i : end + 1])))
            i = end
        if i != len(steps.keys):
            raise ValueError("inconsistent path length")
        return tuple(parts)


def plan(memory: Map, words: tuple[str, ...], avoid: int | None = None) -> Itinerary:
    if not words or any(w not in POSITIONS for w in words):
        raise ValueError("unknown word")
    Goal(words[:1], avoid)
    cost = sum(len(w) - 1 for w in words)
    if cost > BUDGET:
        return Itinerary(words, avoid, "budget")

    @lru_cache(maxsize=16384)
    def suffix(clause: int, pos: int, x: int, binding: Keys) -> Path | None:
        if pos == len(words[clause]):
            if clause + 1 == len(words):
                return Path((), (x,))
            return suffix(clause + 1, 1, x, (x,))
        letter = ALPHABET.index(words[clause][pos])
        for k in range(4):
            nxt = memory.expected(x, k)
            if nxt is None or nxt in (avoid, x):
                continue
            if letter < len(binding):
                if nxt != binding[letter]:
                    continue
                update = binding
            elif nxt not in binding:
                update = (*binding, nxt)
            else:
                continue
            part = suffix(clause, pos + 1, nxt, update)
            if part is not None:
                return Path((k, *part.keys), (x, *part.states))
        return None

    try:
        for start in memory.origins(avoid):
            x = start.states[-1]
            rest = suffix(0, 1, x, (x,))
            if rest is None:
                continue
            if len(start.keys) + cost > BUDGET:
                return Itinerary(words, avoid, "budget")
            return Itinerary(words, avoid, "ready", start.join(rest), len(start.keys))
    finally:
        suffix.cache_clear()
    result = "impossible" if memory.known == CAPACITY or memory.here == avoid else "unknown"
    return Itinerary(words, avoid, result)


class _RouteSection(Map):
    """Reuse the learner's ordinary observation, revision and trial accounting for this section."""

    def __init__(self, memory: Map, goal: Goal, walk: Path):
        super().__init__(memory.here, list(memory.cells), memory.pressed, memory.revisions)
        self.target = goal
        self.walk = walk

    def route(self, goal: Goal) -> Path:
        p = self.walk
        offset = len(p.keys) - goal.cost
        if (
            goal != self.target
            or len(p.states) != len(p.keys) + 1
            or not 0 <= offset <= 7
            or self.here != p.states[0]
            or goal.avoid in p.states
            or not goal.covers(p.states[offset:])
            or any(
                not 0 <= k < 4 or self.expected(p.states[i], k) != p.states[i + 1]
                for i, k in enumerate(p.keys)
            )
        ):
            raise ValueError("no witness for this section")
        return p


def follow(state: Life, room: str, itinerary: Itinerary) -> tuple[Trial, ...]:
    """Called on a disposable copy. A surprise is committed, never retried or hidden."""
    chamber = state.rooms[room]
    if (
        itinerary.path is None
        or itinerary.decision != "ready"
        or any(not state.basis(s) for s in itinerary.words)
        or itinerary != plan(chamber.graph, itinerary.words, itinerary.avoid)
    ):
        raise ValueError("no current itinerary")
    receipts = []
    for goal, part in itinerary.sections():
        chamber.graph = _RouteSection(chamber.graph, goal, part)
        trip = state.practice(room, goal)
        chamber.graph = Map.read(chamber.graph.pack())
        receipts.append(trip)
        if trip.attempt.decision == "changed":
            break
        if (
            trip.attempt.decision != "done"
            or trip.attempt.seen != part.states
            or tuple(s.key for s in trip.attempt.steps) != part.keys
        ):
            raise RuntimeError("inconsistent execution")
    return tuple(receipts)
