"""Compose observed input requirements into dependency chains; no simulator access."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .recipes import ACCEPT, ALL, COUNT, INDEXES, RULES, SLOTS, Notebook, integer, members
from .relations import Chart, Parallels, witnesses


@dataclass(frozen=True, slots=True)
class Chain:
    steps: tuple[int, ...]
    searched: int

    def before(self, start: int, index: int) -> int:
        return start | sum(1 << i for i in self.steps[:index])


def possible(support: int, stock: int, *, optimistic: bool) -> bool:
    ready = support & ACCEPT[stock]
    return bool(ready) if optimistic else ready == support


def compose(
    options: tuple[int, ...], goal: int, stock: int = 0, blocked: int = 0, *, optimistic: bool = False
) -> Chain | None:
    """Minimize the number of operations. No cost is assigned to physical travel here."""
    if len(options) != COUNT or any(n <= 0 for n in options):
        raise ValueError("unknown operation")
    integer(goal, COUNT - 1)
    if integer(stock, ALL) & integer(blocked, ALL):
        raise ValueError("conflicting availability")
    target = 1 << goal
    queue: deque[tuple[int, tuple[int, ...]]] = deque([(stock, ())])
    visited = {stock}
    expanded = 0
    while queue:
        mask, trail = queue.popleft()
        if mask & target:
            return Chain(trail, expanded)
        expanded += 1
        for lamp in SLOTS:
            bit = 1 << lamp
            if (mask | blocked) & bit or (mask | bit) in visited:
                continue
            if possible(options[lamp], mask, optimistic=optimistic):
                visited.add(mask | bit)
                queue.append((mask | bit, (*trail, lamp)))
    return None


def explain(board: Notebook, goal: int, stock: int = 0, blocked: int = 0) -> tuple[str, Chain | None]:
    """Only local evidence can support a factual claim. Unknown is an explicit outcome."""
    if not board.calibrated:
        return "unknown", None
    choices = Parallels().support(board, provisional=False)
    route = compose(choices, goal, stock, blocked)
    if route:
        return "yes", route
    if compose(choices, goal, stock, blocked, optimistic=True):
        return "unknown", None
    return "no", None


def premises(rule: int, stock: int) -> tuple[int, ...]:
    for term in RULES[rule]:
        if stock & term == term:
            return members(term)
    raise ValueError("rule not satisfied")


@dataclass(frozen=True, slots=True)
class Skill:
    """A successful, observed trace from empty stock with local premise versions."""

    created: int
    steps: tuple[int, ...]
    versions: tuple[int, ...]

    @property
    def target(self) -> int:
        return self.steps[-1]

    def valid(self, board: Notebook) -> bool:
        if not board.calibrated or not self.steps or len(self.steps) != len(self.versions):
            return False
        stock = 0
        for lamp, epoch in zip(self.steps, self.versions, strict=True):
            s = board.at(lamp)
            if (
                (stock >> lamp) & 1
                or s.epoch != epoch
                or s.known is None
                or not possible(s.choices, stock, optimistic=False)
            ):
                return False
            stock |= 1 << lamp
        return True

    @classmethod
    def collect(cls, tick: int, board: Notebook, steps: tuple[int, ...]) -> Skill:
        item = cls(tick, steps, tuple(board.at(v).epoch for v in steps))
        if not item.valid(board):
            raise ValueError("missing skill premise")
        return item

    def pack(self) -> list[Any]:
        return [self.created, list(self.steps), list(self.versions)]

    @classmethod
    def read(cls, row: list[Any], clock: int, board: Notebook) -> Skill:
        created, trace, versions = row
        if not integer(created, clock) or not 1 <= len(trace) <= COUNT or len(trace) != len(versions):
            raise ValueError("invalid skill")
        item = cls(
            created,
            tuple(integer(t, COUNT - 1) for t in trace),
            tuple(integer(v, clock) for v in versions),
        )
        if not item.valid(board) or any(board.at(k).discovered > created for k in item.steps):
            raise ValueError("stale skill version")
        return item


@lru_cache(maxsize=384)
def review(chart: Chart) -> tuple[tuple[int, int], ...]:
    return tuple((i, k) for i in SLOTS for k in witnesses(i, chart[i]))


def inspection(board: Notebook, ordinal: int, focus: bool) -> tuple[int, int, bool]:
    """Spend at most one in four checks on the most often disproved rule.

    An old rule can suggest a distinguishing trial. Its answer never returns
    without a local observation. Other checks still traverse all boundaries.
    """
    chart = board.chart
    if not chart:
        raise ValueError("incomplete chart")
    if focus:
        candidates = [
            s for s in board.switches.values() if s.retired is not None and s.retired != chart[s.lamp]
        ]
        if candidates:
            if ordinal % 4 == 3:
                slot = max(candidates, key=lambda s: (s.epoch, -s.key))
                retired = slot.retired
                if retired is None:
                    raise ValueError("missing rival")
                for mask in INDEXES:
                    if (
                        not (mask >> slot.lamp) & 1
                        and ((ACCEPT[mask] >> retired) ^ (ACCEPT[mask] >> chart[slot.lamp])) & 1
                    ):
                        return slot.lamp, mask, True
                raise ValueError("indistinguishable rival")
            ordinal -= ordinal // 4
    probes = review(chart)
    lamp, mask = probes[ordinal % len(probes)]
    return lamp, mask, False


def next_goal(board: Notebook, trips: tuple[int, ...]) -> tuple[int, Chain]:
    """Prefer the least explored effect; break ties by the longest minimum chain."""
    if board.chart is None or len(trips) != COUNT:
        raise ValueError("incomplete chart")
    support = Parallels().support(board, provisional=False)
    plans = []
    for i in SLOTS:
        if trips[i] == min(trips):
            result = compose(support, i)
            if result:
                plans.append((i, result))
    if not plans:
        raise ValueError("no supported goals")
    return max(plans, key=lambda pair: (len(pair[1].steps), -pair[0]))
