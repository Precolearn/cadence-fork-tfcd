"""A transition graph learned only by pressing keys and observing a discrete display."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, NamedTuple, Self

from .patterns import ALPHABET, POSITIONS, shape
from .rhythm import number

Keys = tuple[int, ...]
Press = Callable[[int], int]
CAPACITY = 32
BUDGET = 24


class Path(NamedTuple):
    keys: Keys
    states: Keys

    def join(self, other: Path) -> Path:
        if self.states[-1] != other.states[0]:
            raise ValueError("disconnected segments")
        return Path(self.keys + other.keys, self.states + other.states[1:])


@dataclass(frozen=True, slots=True)
class Goal:
    words: tuple[str, ...]
    avoid: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.words) is not tuple
            or not 1 <= len(self.words) <= 2
            or any(not isinstance(v, str) or v not in POSITIONS for v in self.words)
        ):
            raise ValueError("one or two legitimate orders required")
        if self.avoid is not None:
            number(self.avoid, 7)

    @property
    def cost(self) -> int:
        return sum(len(s) - 1 for s in self.words)

    def covers(self, states: Keys) -> bool:
        if len(states) != self.cost + 1 or self.avoid in states:
            return False
        j = 0
        for w in self.words:
            part = states[j : j + len(w)]
            if any(x == part[i + 1] for i, x in enumerate(part[:-1])) or shape(part) != w:
                return False
            j += len(w) - 1
        return True


class Step(NamedTuple):
    key: int
    expected: int | None
    seen: int

    @property
    def miss(self) -> bool:
        return self.expected is not None and self.expected != self.seen


class Attempt(NamedTuple):
    goal: Goal
    start: int
    steps: tuple[Step, ...]
    decision: str
    planned: int | None
    begin: int | None

    @property
    def seen(self) -> Keys:
        return (self.start, *(s.seen for s in self.steps))

    def validate(self) -> None:
        n = len(self.steps)
        number(self.start, 7)
        if n > BUDGET or self.decision not in ("done", "changed", "unknown", "impossible", "budget"):
            raise ValueError("unknown trial")
        for i, s in enumerate(self.steps):
            number(s.key, 3)
            number(s.seen, 7)
            if s.expected is not None:
                number(s.expected, 7)
            if (s.expected == self.goal.avoid and s.expected is not None) or (s.miss and i + 1 != n):
                raise ValueError("unexpected continuation")
        if (self.start == self.goal.avoid and (n or self.decision != "impossible")) or any(
            s.seen == self.goal.avoid and s.expected is None for s in self.steps
        ):
            raise ValueError("unplanned move under exclusion")
        if (self.decision == "changed") != any(s.miss for s in self.steps):
            raise ValueError("unreported surprise")
        if self.planned is None:
            if self.begin is not None or self.decision in ("done", "budget"):
                raise ValueError("missing route")
            return
        number(self.planned, n)
        if (
            self.begin is None
            or not self.planned <= number(self.begin, BUDGET + 7) <= self.planned + 7
            or any(s.expected is None for s in self.steps[self.planned :])
        ):
            raise ValueError("incomplete plan")
        if self.decision == "done":
            if not self.goal.covers(self.seen[self.begin :]):
                raise ValueError("incorrect demonstration")
        elif self.decision == "changed":
            if not self.planned < n <= self.begin + self.goal.cost:
                raise ValueError("bad stop")
        elif self.decision != "budget" or self.planned != n:
            raise ValueError("inconsistent decision")

    def pack(self) -> list[Any]:
        return [
            list(self.goal.words),
            self.goal.avoid,
            self.start,
            [list(i) for i in self.steps],
            self.decision,
            self.planned,
            self.begin,
        ]

    @classmethod
    def read(cls, v: list[Any]) -> Attempt:
        words, avoid, start, raw, outcome, planned, begin = v
        if len(raw) > BUDGET:
            raise ValueError("over budget")
        value = cls(
            Goal(tuple(words), avoid), start, tuple(Step(*r) for r in raw), outcome, planned, begin
        )
        value.validate()
        if value.pack() != v:
            raise ValueError("trial shape")
        return value


@dataclass(slots=True)
class Map:
    here: int
    cells: list[int | None] = field(default_factory=lambda: [None] * CAPACITY)
    pressed: int = 0
    revisions: int = 0

    @property
    def known(self) -> int:
        return CAPACITY - self.cells.count(None)

    def expected(self, x: int, key: int) -> int | None:
        return self.cells[4 * x + key]

    def origins(self, avoid: int | None = None) -> Iterator[Path]:
        if self.here == avoid:
            return
        queue = deque([Path((), (self.here,))])
        visited = {self.here}
        while queue:
            path = queue.popleft()
            yield path
            x = path.states[-1]
            for k in range(4):
                value = self.expected(x, k)
                if value is not None and value != avoid and value not in visited:
                    visited.add(value)
                    queue.append(Path((*path.keys, k), (*path.states, value)))

    def frontier(self) -> Keys | None:
        for path in self.origins():
            now = path.states[-1]
            for key in range(4):
                if self.expected(now, key) is None:
                    return (*path.keys, key)
        return None

    def route(self, goal: Goal) -> Path | None:
        # Each clause uses its own local binding. Only the last display crosses a join.
        @lru_cache(maxsize=8192)
        def solve(index: int, slot: int, x: int, binding: Keys) -> Path | None:
            if slot == len(goal.words[index]):
                if index + 1 == len(goal.words):
                    return Path((), (x,))
                return solve(index + 1, 1, x, (x,))
            letter = ALPHABET.index(goal.words[index][slot])
            for k in range(4):
                y = self.expected(x, k)
                if y is None or y == x or y == goal.avoid:
                    continue
                if letter < len(binding):
                    if binding[letter] != y:
                        continue
                    updated = binding
                elif y not in binding:
                    updated = (*binding, y)
                else:
                    continue
                tail = solve(index, slot + 1, y, updated)
                if tail is not None:
                    return Path((k, *tail.keys), (x, *tail.states))
            return None

        try:
            for part in self.origins(goal.avoid):
                v = part.states[-1]
                finish = solve(0, 1, v, (v,))
                if finish is not None:
                    return part.join(finish)
            return None
        finally:
            solve.cache_clear()

    def act(self, k: int, press: Press) -> Step:
        number(k, 3)
        now = self.here
        prior = self.expected(now, k)
        total = number(self.pressed + 1)
        seen = number(press(k), 7)
        result = Step(k, prior, seen)
        if result.miss:
            self.revisions += 1
            self.cells = [None] * CAPACITY
        self.pressed = total
        self.cells[4 * now + k] = seen
        self.here = seen
        return result

    def seek(self, press: Press, limit: int) -> tuple[Step, ...]:
        number(limit, BUDGET)
        results: list[Step] = []
        while len(results) < limit:
            keys = self.frontier()
            if not keys:
                break
            for k in keys[: limit - len(results)]:
                step = self.act(k, press)
                results.append(step)
                if step.miss:
                    return tuple(results)
        return tuple(results)

    def attempt(self, goal: Goal, press: Press, *, limit: int = BUDGET) -> Attempt:
        number(limit, BUDGET)
        start = self.here
        records: list[Step] = []
        planned = begin = None
        while True:
            remaining = limit - len(records)
            path = self.route(goal)
            if path is not None:
                planned = len(records)
                begin = planned + len(path.keys) - goal.cost
                if len(path.keys) > remaining:
                    status = "budget"
                    break
                for key in path.keys:
                    step = self.act(key, press)
                    records.append(step)
                    if step.miss:
                        break
                status = "changed" if records[-1].miss else "done"
                break
            if self.known == CAPACITY or goal.avoid == self.here:
                status = "impossible"
                break
            if not remaining or goal.avoid is not None or not (front := self.frontier()):
                # An unknown key cannot be relied on to avoid a forbidden display.
                status = "unknown"
                break
            for key in front[:remaining]:
                step = self.act(key, press)
                records.append(step)
                if step.miss:
                    break
            if records[-1].miss:
                status = "changed"
                break
        result = Attempt(goal, start, tuple(records), status, planned, begin)
        result.validate()
        return result

    def pack(self) -> list[Any]:
        return [self.here, list(self.cells), self.pressed, self.revisions]

    @classmethod
    def read(cls, row: list[Any]) -> Self:
        at, cells, pressed, revisions = row
        if type(cells) is not list or len(cells) != CAPACITY:
            raise ValueError("bad memory capacity")
        n = number(pressed)
        result = cls(
            number(at, 7), [None if x is None else number(x, 7) for x in cells], n, number(revisions, n)
        )
        if (n and (result.here not in result.cells or n < result.known + revisions)) or (
            not n and result.known
        ):
            raise ValueError("impossible device history")
        return result
