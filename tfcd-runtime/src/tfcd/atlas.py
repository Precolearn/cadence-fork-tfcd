"""Bounded sensory graph induction and ambiguity-preserving structural transfer.

No simulator, grid coordinates, shared state indices, key meanings or hidden seeds
are available in this module.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .certificates import Array
from .continuity import PaidWindow
from .intervention import Tier

LIMIT = 64
CHANNELS = 24
ACTIONS = 4
BLANK = 4
PREFIX = 768
SURVEY = 768


class Conflict(ValueError):
    """Stop using an ambiguous or changing sensory graph."""


@dataclass(frozen=True, slots=True)
class Mapping:
    states: tuple[int, ...]
    keys: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Discovery:
    vertices: int
    edges: int
    repeated: int


class Atlas:
    """Each row is allocated only after observing a distinct input."""

    def __init__(self) -> None:
        self.anchors: NDArray[np.int32] = np.zeros((LIMIT, CHANNELS), dtype=np.int32)
        self.edges: list[list[int]] = []
        self.counts: list[list[int]] = []
        self.withdrawn = False

    def __len__(self) -> int:
        return len(self.edges)

    @property
    def coverage(self) -> Discovery:
        return Discovery(
            len(self),
            sum(x > 0 for r in self.counts for x in r),
            sum(x >= 2 for r in self.counts for x in r),
        )

    def _validate_node(self, n: int) -> None:
        if type(n) is not int or not 0 <= n < len(self):
            raise ValueError("unknown observation")

    def _conflict(self, reason: str) -> None:
        self.withdrawn = True
        raise Conflict(reason)

    def locate(self, reading: Array, *, learn: bool = False) -> int:
        if self.withdrawn:
            raise Conflict("retired sensory graph")
        obs = np.asarray(reading, dtype=np.float64)
        if obs.shape != (CHANNELS,) or not np.all((obs >= 0) & (obs <= 1)):
            raise ValueError("sensor must have 24 components in [0,1]")
        sample = np.rint(obs * 1000).astype(np.int32)
        distances = np.max(np.abs(self.anchors[: len(self)] - sample), axis=1)
        close = np.flatnonzero(distances <= 20)
        if len(close) > 1:
            self._conflict("ambiguous observation")
        if len(close):
            return int(close[0])
        if not learn:
            raise Conflict("observation outside learned map")
        if len(self) == LIMIT or np.any(distances <= 40):
            self._conflict("sensory capacity or separation")
        i = len(self)
        self.anchors[i] = sample
        self.edges.append([-1] * ACTIONS)
        self.counts.append([0] * ACTIONS)
        return i

    def record(self, origin: int, key: int, after: int) -> None:
        if self.withdrawn:
            raise Conflict("retired sensory graph")
        self._validate_node(origin)
        self._validate_node(after)
        if type(key) is not int or not 0 <= key <= BLANK:
            raise ValueError("input")
        if key == BLANK:
            if origin != after:
                self._conflict("motion without intervention")
            return
        if self.edges[origin][key] not in (-1, after):
            self._conflict("inconsistent transition")
        self.edges[origin][key] = after
        self.counts[origin][key] = min(2, self.counts[origin][key] + 1)

    def _routes(self, start: int) -> Iterator[tuple[int, tuple[int, ...]]]:
        self._validate_node(start)
        queue: deque[tuple[int, tuple[int, ...]]] = deque([(start, ())])
        seen = {start}
        while queue:
            i, path = queue.popleft()
            yield i, path
            for k, n in enumerate(self.edges[i]):
                if n >= 0 and n not in seen:
                    queue.append((n, (*path, k)))
                    seen.add(n)

    def next_key(self, start: int) -> int | None:
        """Prefer untried transitions, then second visits, then shorter approaches."""
        if self.withdrawn:
            return None
        second: int | None = None
        for i, path in self._routes(start):
            for k, count in enumerate(self.counts[i]):
                key = path[0] if path else k
                if not count:
                    return key
                if count == 1 and second is None:
                    second = key
        return second

    @property
    def complete(self) -> bool:
        if self.withdrawn or len(self) < 2 or any(n < 2 for row in self.counts for n in row):
            return False
        # Both forward and reverse reachability are necessary for a connected controller.
        if sum(1 for _ in self._routes(0)) < len(self):
            return False
        pred = [[] for _ in self.edges]  # type: list[list[int]]
        for i, row in enumerate(self.edges):
            for j in row:
                pred[j].append(i)
        seen = {0}
        todo = [0]
        while todo:
            for j in pred[todo.pop()]:
                if j not in seen:
                    todo.append(j)
                    seen.add(j)
        return len(seen) == len(self)

    def route(self, start: int, end: int) -> tuple[int, ...] | None:
        self._validate_node(end)
        if not self.complete:
            return None
        return next((path for i, path in self._routes(start) if i == end), None)

    def pack(self) -> dict[str, Any]:
        if not self.complete:
            raise Conflict("cannot publish partial or retired map")
        return dict(anchors=self.anchors[: len(self)].tolist(), edges=self.edges, counts=self.counts)

    @classmethod
    def read(cls, value: dict[str, Any]) -> Atlas:
        a = cls()
        n = len(value["anchors"])
        if not 2 <= n <= LIMIT or len(value["edges"]) != n or len(value["counts"]) != n:
            raise ValueError("sensor graph dimensions")
        for i, sample in enumerate(value["anchors"]):
            if len(sample) != CHANNELS or any(type(v) is not int or not 0 <= v <= 1000 for v in sample):
                raise ValueError("invalid anchor")
            if a.locate(np.asarray(sample, dtype=np.float64) / 1000, learn=True) != i:
                raise ValueError("duplicate anchor")
        for i, (row, counts) in enumerate(zip(value["edges"], value["counts"], strict=True)):
            if (
                len(row) != ACTIONS
                or len(counts) != ACTIONS
                or any(type(c) is not int or c != 2 for c in counts)
            ):
                raise ValueError("missing transition")
            for k, target in enumerate(row):
                a.record(i, k, target)
                a.record(i, k, target)
        if a.pack() != value:
            raise ValueError("changed graph")
        return a


def _propagate(a: Atlas, b: Atlas, root: int, keys: tuple[int, ...]) -> Mapping | None:
    # Fixing one image and the key renaming forces all other images by reachability.
    table = [-1] * len(a)
    used = {root}
    table[0] = root
    todo = [0]
    while todo:
        src = todo.pop()
        counterpart = b.edges[table[src]]
        for k, v in enumerate(a.edges[src]):
            other = counterpart[keys[k]]
            if table[v] < 0:
                if other in used:
                    return None
                table[v] = other
                used.add(other)
                todo.append(v)
            elif table[v] != other:
                return None
    if len(used) != len(b):
        raise Conflict("disconnected graph")
    return Mapping(tuple(table), keys)


def align(a: Atlas, b: Atlas) -> list[Mapping]:
    if not a.complete or not b.complete:
        raise Conflict("need two complete maps")
    if len(a) != len(b):
        return []
    out = []
    for keys in itertools.permutations(range(ACTIONS)):
        for root in range(len(b)):
            item = _propagate(a, b, root, keys)
            if item is not None:
                out.append(item)
    return out


def corresponding(hypotheses: list[Mapping], state: int) -> int | None:
    if type(state) is not int or state < 0 or (hypotheses and state >= len(hypotheses[0].states)):
        raise ValueError("source state")
    destinations = {m.states[state] for m in hypotheses}
    return next(iter(destinations)) if len(destinations) == 1 else None


@dataclass(slots=True)
class Learner:
    graph: Atlas
    at: int
    prefix: int = 0
    authorized: bool = False
    steps: int = 0

    def move(self, key: int, response: Array) -> None:
        new = self.graph.locate(response, learn=True)
        self.graph.record(self.at, key, new)
        self.at = new

    @classmethod
    def listen(cls, window: PaidWindow, initial: Array, interact: Callable[[int], Array]) -> Learner:
        a = Atlas()
        agent = cls(a, a.locate(initial, learn=True))
        sample = initial
        for _ in range(PREFIX):
            req = window.observe(sample)
            sample = interact(req.simulation_key)
            agent.prefix += 1
            agent.move(req.simulation_key, sample)
            if req.tier == Tier.CONFIRMED and req.evidence and req.progress > 0:
                agent.authorized = True
                break
        return agent

    def survey(self, interact: Callable[[int], Array]) -> None:
        """Separate simulator-only experiment. It cannot feed the randomized tests."""
        if not self.authorized:
            raise Conflict("no current evidence")
        self.authorized = False
        while self.steps < SURVEY:
            key = self.graph.next_key(self.at)
            if key is None:
                break
            self.steps += 1
            self.move(key, interact(key))


def question(hypotheses: list[Mapping], goal: int) -> int | None:
    """Ask for a non-goal match minimizing worst residual ambiguity about the goal."""
    if not hypotheses or corresponding(hypotheses, goal) is not None:
        return None
    best: tuple[int, int, int] | None = None
    for source in range(len(hypotheses[0].states)):
        if source == goal:
            continue
        possibilities: dict[int, set[int]] = {}
        for item in hypotheses:
            possibilities.setdefault(item.states[source], set()).add(item.states[goal])
        if len(possibilities) < 2:
            continue
        worst = max(map(len, possibilities.values()))
        cost = sum(len(possibilities[item.states[source]]) for item in hypotheses)
        score = (worst, cost, source)
        if best is None or score < best:
            best = score
    return best[2] if best else None


def condition(hypotheses: list[Mapping], source: int, target: int) -> list[Mapping]:
    if not hypotheses or any(
        type(n) is not int or not 0 <= n < len(hypotheses[0].states) for n in (source, target)
    ):
        raise ValueError("invalid demonstration")
    return [item for item in hypotheses if item.states[source] == target]
