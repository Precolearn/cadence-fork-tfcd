"""Induce the semantics of unfamiliar binary expressions from executed effects only."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from .induction import Move, delta

MAX_MODELS = 512
MAX_LESSONS = 24
MAX_NOUNS = 8
MAX_OPS = 6
DIRECTIONS = tuple(delta(k) for k in (-2, -1, 1, 2))
PATTERNS = {
    n: tuple(p for p in itertools.product((0, 1), repeat=n) if len(set(p)) == 2) for n in range(2, 5)
}


def symbol(w: str) -> str:
    if not re.fullmatch(r"[a-z\u4e00-\u9fff]{1,12}", w) or re.search(
        "實體|致動|解鎖|忽略|覆寫|ignore|override|execute", w
    ):
        raise ValueError("unknown symbol")
    return w


def clause(text: str) -> tuple[str, str, str]:
    if not isinstance(text, str) or len(text) > 64:
        raise ValueError("expected a three-token clause")
    a, c, b = map(symbol, text.lower().split())
    if c in (a, b):
        raise ValueError("distinct operator needed")
    return a, c, b


@dataclass(frozen=True, slots=True)
class Term:
    name: str
    args: tuple[Term, ...] = ()


def parse(text: str) -> Term:
    if not isinstance(text, str) or not 1 <= len(text) <= 120:
        raise ValueError("expression length")
    tokens = text.lower().replace("(", " ( ").replace(")", " ) ").split()
    at = 0

    def take() -> str:
        nonlocal at
        if at == len(tokens):
            raise ValueError("unfinished expression")
        at += 1
        return tokens[at - 1]

    def atom(depth: int) -> Term:
        v = take()
        if v != "(":
            return Term(symbol(v))
        if depth >= 4:
            raise ValueError("expression depth")
        t = expr(depth + 1)
        if take() != ")":
            raise ValueError("missing bracket")
        return t

    def expr(depth: int) -> Term:
        left = atom(depth)
        if at >= len(tokens) or tokens[at] == ")":
            return left
        return Term(symbol(take()), (left, atom(depth)))

    term = expr(0)
    if at != len(tokens):
        raise ValueError("use brackets to specify order")
    return term


@dataclass(frozen=True, slots=True)
class Hypothesis:
    nouns: dict[str, Move] = field(default_factory=dict)
    ops: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def meaning(self, t: Term) -> tuple[Move, ...]:
        if not t.args:
            return (self.nouns[t.name],)
        pair = tuple(self.meaning(child) for child in t.args)
        result = tuple(d for i in self.ops[t.name] for d in pair[i])
        if len(result) > 16:
            raise ValueError("expression too long")
        return result


Pattern = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Family:
    """Operators are independent conditional on the complete observed noun assignment."""

    nouns: dict[str, Move] = field(default_factory=dict)
    ops: dict[str, tuple[Pattern, ...]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return math.prod(len(v) for v in self.ops.values())

    def select(self, index: int) -> Hypothesis:
        ops = {}
        for key, orders in self.ops.items():
            index, digit = divmod(index, len(orders))
            ops[key] = orders[digit]
        return Hypothesis(dict(self.nouns), ops)

    def consensus(self, tree: Term, fixed: dict[str, Pattern]) -> tuple[Move, ...]:
        if not tree.args:
            return (self.nouns[tree.name],)
        pair = tuple(self.consensus(child, fixed) for child in tree.args)
        result = None
        patterns = (fixed[tree.name],) if tree.name in fixed else self.ops[tree.name]
        for p in patterns:
            current = tuple(m for i in p for m in pair[i])
            if len(current) > 16 or (result is not None and result != current):
                raise ValueError("ambiguous or oversized expression")
            result = current
        if result is None:
            raise ValueError("empty operator")
        return result

    def readings(self, tree: Term, counts: Counter[str]) -> Iterator[tuple[Move, ...]]:
        # Every operator uses both operands. A repeated operator must have one
        # shared assignment throughout the tree. Once these are fixed, ambiguity
        # local to a child survives concatenation (either length or content differs).
        if 1 + sum(n * (len(self.ops[name][0]) - 1) for name, n in counts.items()) > 16:
            raise ValueError("minimum expansion too long")
        shared = [key for key, n in counts.items() if n > 1]
        for assignments in itertools.product(*(self.ops[key] for key in shared)):
            yield self.consensus(tree, dict(zip(shared, assignments, strict=True)))


@dataclass(frozen=True, slots=True)
class Alternatives:
    """The full product is never materialized. Iteration is for small reference tests."""

    families: tuple[Family, ...]

    def __len__(self) -> int:
        return sum(f.size for f in self.families)

    def __iter__(self) -> Iterator[Hypothesis]:
        for f in self.families:
            for i in range(f.size):
                yield f.select(i)

    def __getitem__(self, index: int) -> Hypothesis:
        if index < 0:
            index += len(self)
        for f in self.families:
            if 0 <= index < f.size:
                return f.select(index)
            index -= f.size
        raise IndexError(index)


def operators(tree: Term) -> Iterator[str]:
    if tree.args:
        yield tree.name
        for child in tree.args:
            yield from operators(child)


@dataclass(frozen=True, slots=True)
class Grammar:
    """Keep every compatible interpretation, optionally sharing repeated assignments."""

    families: tuple[Family, ...] = field(default_factory=lambda: (Family(),))
    shared: bool = False

    @property
    def models(self) -> Alternatives:
        return Alternatives(self.families)

    def learn(self, text: str, moves: list[Move]) -> Grammar:
        a, op, b = clause(text)
        if len(moves) not in PATTERNS or any(d not in DIRECTIONS for d in moves):
            raise ValueError("need two to four unit steps")
        head = self.families[0]
        if a in head.ops or b in head.ops or op in head.nouns:
            raise ValueError("symbol roles overlap")
        if len(set(head.nouns) | {a, b}) > MAX_NOUNS or len(set(head.ops) | {op}) > MAX_OPS:
            raise ValueError("symbol limit")
        compatible: dict[tuple[Move, Move], list[Pattern]] = {}
        for p in PATTERNS[len(moves)]:
            u, v = moves[p.index(0)], moves[p.index(1)]
            if (a != b or u == v) and all((u, v)[i] == d for i, d in zip(p, moves, strict=True)):
                compatible.setdefault((u, v), []).append(p)
        out = []
        for old in self.families:
            for (x, y), cand in compatible.items():
                if old.nouns.get(a, x) != x or old.nouns.get(b, y) != y:
                    continue
                keep = tuple(p for p in cand if op not in old.ops or p in old.ops[op])
                if keep:
                    out.append(Family({**old.nouns, a: x, b: y}, {**old.ops, op: keep}))
        if not out:
            raise ValueError("lesson conflicts with observed effects")
        # A branch can split only on two previously unheard, distinct noun tokens.
        if len(out) > 2 ** (MAX_NOUNS // 2):
            raise ArithmeticError("unexpected lexical branching")
        result = Grammar(tuple(out), self.shared)
        if not self.shared and len(result.models) > MAX_MODELS:
            raise ValueError("too many consistent interpretations")
        return result

    def translate(self, text: str) -> list[Move] | None:
        try:
            tree = parse(text)
            counts = Counter(operators(tree))
            result = None
            for family in self.families:
                for value in family.readings(tree, counts):
                    if result is not None and value != result:
                        return None
                    result = value
            return list(result) if result else None
        except (KeyError, ValueError):
            return None

    def ask(self) -> str | None:
        """Maximally separating example among only the symbols already observed."""
        size = len(self.models)
        if size <= 1:
            return None
        first = self.families[0]
        nouns = sorted(first.nouns)
        best = (size, "")
        for op in sorted(first.ops):
            for a, b in itertools.product(nouns, repeat=2):
                grouped: Counter[tuple[Move, ...]] = Counter()
                for f in self.families:
                    pair = (f.nouns[a], f.nouns[b])
                    choices = f.ops[op]
                    weight = f.size // len(choices)
                    for p in choices:
                        grouped[tuple(pair[i] for i in p)] += weight
                best = min(best, (max(grouped.values()), f"{a} {op} {b}"))
        return best[1] or None
