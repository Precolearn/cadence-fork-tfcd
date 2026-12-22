"""Small, auditable transition programs induced from repeated simulator observations.

Two integer sensors with a declared range. No simulator transition code is imported here.
Reserve one diagonal of states for shadow evaluation, separately from final task tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

State = tuple[int, int]
Move = tuple[int, int]
Boundary = tuple[int, bool]  # signed channel (±1,±2), cyclic or saturating
Example = tuple[State, State]


def point(raw: Any, size: int) -> State:
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2
        or any(type(v) is not int or not 0 <= v < size for v in raw)
    ):
        raise ValueError("expected a bounded two-channel state")
    return raw[0], raw[1]


def delta(code: int) -> Move:
    if type(code) is not int or abs(code) not in (1, 2):
        raise ValueError("unknown displacement")
    sign = 1 if code > 0 else -1
    return (sign, 0) if abs(code) == 1 else (0, sign)


def move(x: State, op: Boundary, size: int) -> State:
    dx, dy = delta(op[0])

    def limit(v: int) -> int:
        return v % size if op[1] else min(size - 1, max(0, v))

    return limit(x[0] + dx), limit(x[1] + dy)


@dataclass(frozen=True, slots=True)
class Rule:
    left: Boundary
    right: Boundary
    axis: int = -1
    cut: int = 0

    def op(self, x: State) -> Boundary:
        return self.left if self.axis < 0 or x[self.axis] < self.cut else self.right

    def predict(self, x: State, size: int) -> State:
        return move(x, self.op(x), size)

    @property
    def nodes(self) -> int:
        return 1 if self.axis < 0 else 3

    def describe(self) -> str:
        def name(b: Boundary) -> str:
            return {1: "X+1", -1: "X−1", 2: "Y+1", -2: "Y−1"}[b[0]] + (" 循環" if b[1] else " 截止")

        if self.axis < 0:
            return name(self.left)
        return f"{'XY'[self.axis]} < {self.cut} 時 {name(self.left)}，否則 {name(self.right)}"

    def pack(self) -> dict[str, Any]:
        return dict(left=list(self.left), right=list(self.right), axis=self.axis, cut=self.cut)

    @classmethod
    def read(cls, raw: dict[str, Any], size: int) -> Rule:
        def branch(v: Any) -> Boundary:
            if not isinstance(v, list) or len(v) != 2 or type(v[1]) is not bool:
                raise ValueError("branch")
            delta(v[0])
            return v[0], v[1]

        axis, cut = raw["axis"], raw["cut"]
        if (
            type(axis) is not int
            or type(cut) is not int
            or not ((axis == -1 and cut == 0) or (axis in (0, 1) and 0 < cut < size))
        ):
            raise ValueError("predicate")
        return cls(branch(raw["left"]), branch(raw["right"]), axis, cut)


def _fits(rows: list[Example], size: int) -> list[Boundary]:
    if len(rows) < 3:
        return []
    return [
        (d, loop)
        for d in (-2, -1, 1, 2)
        for loop in (False, True)
        if all(move(a, (d, loop), size) == b for a, b in rows)
    ]


def propose(rows: list[Example], size: int) -> Rule | None:
    """Minimum structure first. Avoid guessing an unseen boundary or ambiguous split."""
    simple = _fits(rows, size)
    if len(simple) == 1:
        return Rule(simple[0], simple[0])
    if simple:
        return None
    unique = set()
    for axis in (0, 1):
        for cut in range(1, size):
            lo = _fits([(a, b) for a, b in rows if a[axis] < cut], size)
            hi = _fits([(a, b) for a, b in rows if a[axis] >= cut], size)
            for left in lo:
                for r in hi:
                    if left != r:
                        unique.add(Rule(left, r, axis, cut))
    return next(iter(unique)) if len(unique) == 1 else None


@dataclass(slots=True)
class Edge:
    end: State
    hits: int
    when: int


@dataclass(slots=True)
class Model:
    size: int
    cells: list[dict[State, Edge]] = field(default_factory=lambda: [{} for _ in range(4)])
    rules: dict[int, Rule] = field(default_factory=dict)
    previous: dict[int, Rule] = field(default_factory=dict)
    tried: list[int] = field(default_factory=lambda: [0] * 4)
    # 0 means clear. Other values encode a quarantined source cell plus one.
    doubts: list[int] = field(default_factory=lambda: [0] * 4)
    latest: int = 0
    promotions: int = 0
    rejections: int = 0
    withdrawals: int = 0
    checks: int = 0

    def __post_init__(self) -> None:
        if type(self.size) is not int or not 5 <= self.size <= 8:
            raise ValueError("world size")

    def ingest(self, before: State, key: int, after: State, when: int) -> bool:
        if type(key) is not int or not 0 <= key < 4:
            raise ValueError("invalid key")
        before, after = point(before, self.size), point(after, self.size)
        if type(when) is not int or not self.latest < when < 1 << 63:
            raise ValueError("nonmonotonic event")
        self.latest = when
        origin = before[0] * self.size + before[1] + 1
        bank = self.cells[key]
        e = bank.get(before)
        r = self.rules.get(key)
        if r and r.predict(before, self.size) != after:
            # Quarantine one surprise without deleting its original evidence.
            if not self.doubts[key]:
                self.doubts[key] = origin
                return False
            self.previous[key] = self.rules.pop(key)
            bank.clear()
            self.tried[key] = 0
            self.withdrawals += 1
            self.doubts[key] = 0
            e = None
        elif r and self.doubts[key] == origin:
            self.doubts[key] = 0
        if e is None or e.end != after:
            bank[before] = Edge(after, 1, when)
            self.tried[key] = 0
        else:
            e.hits = min(255, e.hits + 1)
            e.when = when
        return bool(r and key not in self.rules)

    def examples(self, key: int) -> tuple[list[Example], list[Example]]:
        train: list[Example] = []
        test: list[Example] = []
        for a, e in self.cells[key].items():
            if e.hits >= 2:
                (test if (a[0] + 2 * a[1]) % self.size == 0 else train).append((a, e.end))
        return train, test

    def consolidate(self) -> None:
        for key in range(4):
            if key in self.rules:
                continue
            train, shadow = self.examples(key)
            n = len(train) + len(shadow)
            if len(train) < 8 or len(shadow) < 2 or self.tried[key] == n:
                continue
            self.tried[key] = n
            self.checks += 1
            candidate = propose(train, self.size)
            if candidate is None:
                continue
            if not all(candidate.predict(x, self.size) == y for x, y in shadow):
                self.rejections += 1
                continue
            self.rules[key] = candidate
            self.promotions += 1

    def available(self) -> bool:
        return len(self.rules) == 4 and not any(self.doubts)

    def infer(self, x: State, k: int) -> State:
        x = point(x, self.size)
        if type(k) is not int or k not in self.rules or self.doubts[k]:
            raise ValueError("unverified transition")
        return self.rules[k].predict(x, self.size)

    def action_for(self, x: State, role: Move) -> int | None:
        keys = [k for k, r in self.rules.items() if not self.doubts[k] and delta(r.op(x)[0]) == role]
        return keys[0] if len(keys) == 1 else None

    def plan(self, start: State, goal: State, blocked: State | None = None) -> list[int] | None:
        start, goal = point(start, self.size), point(goal, self.size)
        if blocked is not None:
            blocked = point(blocked, self.size)
        if not self.available() or blocked in (start, goal):
            return None
        frontier: deque[tuple[State, list[int]]] = deque([(start, [])])
        seen = {start}
        while frontier:
            x, path = frontier.popleft()
            if x == goal:
                return path
            for k in range(4):
                y = self.infer(x, k)
                if y != blocked and y not in seen:
                    seen.add(y)
                    frontier.append((y, [*path, k]))
        return None

    def pack(self) -> dict[str, Any]:
        return dict(
            size=self.size,
            latest=self.latest,
            rows=[
                [[list(s), list(e.end), e.hits, e.when] for s, e in bank.items()] for bank in self.cells
            ],
            rules={str(k): r.pack() for k, r in self.rules.items()},
            previous={str(k): r.pack() for k, r in self.previous.items()},
            tried=self.tried,
            doubts=self.doubts,
            promotions=self.promotions,
            rejections=self.rejections,
            withdrawals=self.withdrawals,
            checks=self.checks,
        )

    @classmethod
    def read(cls, raw: dict[str, Any], clock: int) -> Model:
        m = cls(raw["size"])
        m.latest = raw["latest"]
        if type(m.latest) is not int or not 0 <= m.latest <= clock:
            raise ValueError("program clock")
        for k, rows in enumerate(raw["rows"]):
            if k >= 4 or len(rows) > m.size**2:
                raise ValueError("excess cells")
            for a, b, h, t in rows:
                if type(h) is not int or type(t) is not int or not 1 <= h <= 255 or not 0 < t <= clock:
                    raise ValueError("edge counter")
                m.cells[k][point(a, m.size)] = Edge(point(b, m.size), h, t)
        for name, bank in (("rules", m.rules), ("previous", m.previous)):
            for k, r in raw[name].items():
                if k not in ("0", "1", "2", "3"):
                    raise ValueError("action")
                bank[int(k)] = Rule.read(r, m.size)
        for counter, values, max_value in (
            ("tried", m.tried, m.size**2),
            ("doubts", m.doubts, m.size**2),
        ):
            if len(raw[counter]) != 4 or any(
                type(v) is not int or not 0 <= v <= max_value for v in raw[counter]
            ):
                raise ValueError("invalid program counters")
            values[:] = raw[counter]
        for name in ("promotions", "rejections", "withdrawals", "checks"):
            if type(raw[name]) is not int or not 0 <= raw[name] <= clock * 4:
                raise ValueError("invalid history")
            setattr(m, name, raw[name])
        for key, r in m.rules.items():
            train, shadow = m.examples(key)
            if (
                len(train) < 8
                or len(shadow) < 2
                or propose(train, m.size) != r
                or any(r.predict(a, m.size) != b for a, b in shadow)
            ):
                raise ValueError("rule no longer justified by retained data")
        if any(b != 0 and k not in m.rules for k, b in enumerate(m.doubts)) or any(
            e.when > m.latest for bank in m.cells for e in bank.values()
        ):
            raise ValueError("unjustified evidence")
        if m.pack() != raw:
            raise ValueError("noncanonical model")
        return m
