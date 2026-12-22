"""Induce a shared relation from answers on concrete histories. No name is a predicate."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple, TypeVar

V = TypeVar("V", bound=Hashable)
MIN = 3
MAX = 7
ALPHABET = "ABCDEFG"


def shape(path: Sequence[V]) -> str:
    """Give each distinct state a new letter on first occurrence."""
    if not MIN <= len(path) <= MAX:
        raise ValueError("three to seven confirmed states required")
    seen: dict[V, str] = {}
    prev = ""
    parts = []
    for state in path:
        if state not in seen:
            seen[state] = ALPHABET[len(seen)]
        new = seen[state]
        if new == prev:
            raise ValueError("collapse consecutive identical states first")
        parts.append(new)
        prev = new
    return "".join(parts)


def possible() -> tuple[str, ...]:
    pool = ["A"]
    all_paths = []
    for size in range(2, MAX + 1):
        pool = [s + c for s in pool for c in ALPHABET[: len(set(s)) + 1] if s[-1] != c]
        if size >= MIN:
            all_paths.extend(pool)
    return tuple(all_paths)


SHAPES = possible()
POSITIONS = {s: i for i, s in enumerate(SHAPES)}
DOMAIN = (1 << len(SHAPES)) - 1
NAMES = (
    ("末次和首次相同", "末次和首次不同"),
    ("末次和倒數第三次相同", "末次和倒數第三次不同"),
    ("末次和第二次相同", "末次和第二次不同"),
    ("倒數第二次和首次相同", "倒數第二次和首次不同"),
    ("第三次和首次相同", "第三次和首次不同"),
    ("第二次和倒數第二次相同", "第二次和倒數第二次不同"),
    ("末次的狀態曾經出現", "末次出現新狀態"),
    ("起點曾在中途再現", "起點沒有在中途再現"),
    ("末次狀態在中途出現過", "末次狀態沒有在中途出現過"),
    ("末次以前已經有重複", "末次以前沒有重複"),
    ("有狀態出現至少三次", "各狀態至多出現兩次"),
    ("只有兩種狀態", "有三種以上狀態"),
    ("至多三種狀態", "有四種以上狀態"),
    ("只有一種狀態出現多次", "重複出現的狀態種類數不是一"),
)


def relations(s: str) -> tuple[bool, ...]:
    repeats = [s.count(x) for x in set(s)]
    return (
        s[0] == s[-1],
        s[-1] == s[-3],
        s[-1] == s[1],
        s[-2] == s[0],
        s[0] == s[2],
        s[1] == s[-2],
        s[-1] in s[:-1],
        s[0] in s[1:-1],
        s[-1] in s[1:-1],
        len(set(s[:-1])) < len(s) - 1,
        max(repeats) >= 3,
        len(repeats) == 2,
        len(repeats) <= 3,
        sum(n >= 2 for n in repeats) == 1,
    )


class Rule(NamedTuple):
    description: str
    true: int
    size: int


@lru_cache(maxsize=1)
def catalogue() -> tuple[Rule, ...]:
    table = [relations(s) for s in SHAPES]
    literals: list[Rule] = []
    for (yes, no), column in zip(NAMES, zip(*table, strict=True), strict=True):
        truth = sum(1 << i for i, v in enumerate(column) if v)
        literals.extend((Rule(yes, truth, 1), Rule(no, DOMAIN ^ truth, 1)))
    unique = {r.true: r for r in reversed(literals)}
    for a, b in combinations(literals, 2):
        for op, bits in (("且", a.true & b.true), ("或", a.true | b.true)):
            if bits not in (0, DOMAIN) and bits not in unique:
                unique[bits] = Rule(f"（{a.description}）{op}（{b.description}）", bits, 2)
    return tuple(sorted(unique.values(), key=lambda r: (r.size, len(r.description), r.description)))


@lru_cache(maxsize=1)
def matrix() -> dict[str, int]:
    return {
        s: sum((1 << i) for i, r in enumerate(catalogue()) if r.true >> j & 1)
        for j, s in enumerate(SHAPES)
    }


class Split(NamedTuple):
    key: str
    yes: int
    no: int


@dataclass(frozen=True, slots=True)
class Meaning:
    possible: int

    @classmethod
    def fit(cls, labels: Iterable[tuple[str, bool]]) -> Meaning:
        active = (1 << len(catalogue())) - 1
        for s, flag in labels:
            if s not in POSITIONS or type(flag) is not bool:
                raise ValueError("unknown relation sample")
            active &= matrix()[s] if flag else ~matrix()[s]
        return cls(active)

    @property
    def count(self) -> int:
        return self.possible.bit_count()

    def read(self, key: str) -> bool | None:
        if key not in POSITIONS:
            raise ValueError("unconfirmed order")
        if not self.possible:
            return None
        agree = self.possible & matrix()[key]
        if not agree:
            return False
        return True if agree == self.possible else None

    def examples(self, limit: int = 3) -> tuple[Rule, ...]:
        active = self.possible
        values: list[Rule] = []
        while active and len(values) < limit:
            first = active & -active
            values.append(catalogue()[first.bit_length() - 1])
            active -= first
        return tuple(values)

    def ask(self, pool: Iterable[str]) -> Split | None:
        """Choose the observation whose largest answer branch leaves the fewest alternatives."""
        best: tuple[int, int, str] | None = None
        winner = None
        for s in pool:
            yes = (self.possible & matrix()[s]).bit_count()
            no = self.count - yes
            if not yes or not no:
                continue
            rank = (max(yes, no), len(s), s)
            if best is None or rank < best:
                best = rank
                winner = Split(s, yes, no)
        return winner
