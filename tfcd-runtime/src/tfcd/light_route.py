"""Plan a demonstrated order using only hypothesized effects of actions on input lamps."""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from typing import Any, NamedTuple, Self

from .circuits import CLASSES, DOMAIN, prepare, pulse
from .joint_rules import POSSIBLE
from .patterns import ALPHABET, POSITIONS, shape
from .rhythm import number

LIMIT = 16
SITES = (0, 1, 2)
ANY = "???"


def matches(x: int, pattern: str) -> bool:
    return all(v == "?" or int(v) == (x >> j & 1) for j, v in enumerate(pattern))


class Boundary(NamedTuple):
    before: str = ANY
    after: str = ANY
    protected: int | None = None
    limit: int = LIMIT

    @classmethod
    def read(cls, fields: list[Any]) -> Self:
        start, end, guard, n = fields
        if not all(isinstance(s, str) and len(s) == 3 and set(s) <= set("01?") for s in (start, end)):
            raise ValueError("expected three values, 0, 1 or ?")
        return cls(start, end, None if guard is None else number(guard, 2), number(n, LIMIT))


class Sequence(NamedTuple):
    keys: tuple[int, ...]
    states: tuple[int, ...]

    def conforms(self, words: tuple[str, ...], edge: Boundary) -> bool:
        if not self.states or len(self.keys) > edge.limit or edge.protected in self.keys:
            return False
        if not matches(self.states[0], edge.before) or not matches(self.states[-1], edge.after):
            return False
        if len(self.states) != len(self.keys) + 1:
            return False
        at = 0
        for word in words:
            if word not in POSITIONS or at + len(word) > len(self.states):
                return False
            group = self.states[at : at + len(word)]
            if any(k == v for k, v in pairwise(group)) or shape(group) != word:
                return False
            at += len(word) - 1
        return at == len(self.keys)


class Paths(NamedTuple):
    total: int = 0
    first: Sequence | None = None


def search(actors: tuple[int, ...], words: tuple[str, ...], edge: Boundary) -> Paths:
    """One common path. No dependence on the plant, its controls, or any true output tag."""
    support = POSSIBLE[DOMAIN[actors[0]]]
    safe = tuple(i for i in SITES if i != edge.protected and all(m // 16 != i for m in actors))
    graph = {}
    for x in support:
        options = []
        for i in safe:
            ys = {pulse(m, x, i) for m in actors}
            if len(ys) == 1:
                y = ys.pop()
                if y != x and y in support:
                    options.append((i, y))
        graph[x] = options

    @lru_cache(maxsize=4096)
    def visit(k: int, j: int, x: int, bindings: tuple[int, ...]) -> Paths:
        if j == len(words[k]):
            if k + 1 < len(words):
                return visit(k + 1, 1, x, (x,))
            return Paths(1, Sequence((), (x,))) if matches(x, edge.after) else Paths()
        slot = ALPHABET.index(words[k][j])
        count = 0
        first = None
        for key, y in graph[x]:
            if slot < len(bindings):
                if bindings[slot] != y:
                    continue
                extended = bindings
            elif y not in bindings:
                extended = (*bindings, y)
            else:
                continue
            suffix = visit(k, j + 1, y, extended)
            if suffix.first is not None:
                count += suffix.total
                if first is None:
                    first = Sequence((key, *suffix.first.keys), (x, *suffix.first.states))
        return Paths(count, first)

    count = 0
    chosen = None
    for x in support:
        if matches(x, edge.before):
            part = visit(0, 1, x, (x,))
            count += part.total
            if chosen is None:
                chosen = part.first
    if chosen and not chosen.conforms(words, edge):
        raise RuntimeError("planned sequence violates a clause")
    return Paths(count, chosen)


class Proposal(NamedTuple):
    decision: str
    cost: int
    common: Paths = Paths()
    feasible: tuple[int, ...] = ()


def plan(actors: tuple[int, ...], words: tuple[str, ...], edge: Boundary) -> Proposal:
    Boundary.read(list(edge))
    if not words or any(w not in POSITIONS for w in words):
        raise ValueError("unknown shape")
    cost = sum(len(w) - 1 for w in words)
    if actors:
        family = CLASSES[DOMAIN[number(actors[0], 47)]]
        if tuple(number(r, 47) for r in actors) != tuple(r for r in family if r in actors):
            raise ValueError("inconsistent starting hypotheses")
    if cost > edge.limit:
        return Proposal("budget", cost)
    if not actors:
        return Proposal("learning", cost)
    shared = search(actors, words, edge)
    if shared.first is not None:
        return Proposal("ready", cost, shared, actors)
    feasible = tuple(m for m in actors if search((m,), words, edge).total)
    return Proposal("identify" if feasible else "impossible", cost, shared, feasible)


class Run(NamedTuple):
    states: tuple[int, ...]
    status: str

    @property
    def pressed(self) -> int:
        return len(self.states) - 1

    @property
    def observed(self) -> int:
        return 3 * len(self.states)


def execute(actual: int, proposal: Sequence) -> Run:
    """Test in the twin only. Observe the start and stop at the first counterexample."""
    observed = [prepare(actual, proposal.states[0])]
    if observed[0] != proposal.states[0]:
        return Run(tuple(observed), "start")
    for key, expected in zip(proposal.keys, proposal.states[1:], strict=True):
        y = pulse(actual, observed[-1], key)
        observed.append(y)
        if y != expected:
            return Run(tuple(observed), "changed")
    return Run(tuple(observed), "done")
