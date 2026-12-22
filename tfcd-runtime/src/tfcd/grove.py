"""Small decision trees induced from named examples. A vote never consults prior labels."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import NamedTuple, TypeAlias

from .field import word_ok
from .movement import BAND, WIDTH, Code, checked

VOTERS = 9
DEPTH = 9
PER_WORD = 16
CAP = 24
CHUNK = 20
Examples: TypeAlias = tuple[tuple[str, Code], ...]
ALL = tuple(range(WIDTH))
PORTABLE = tuple(j for j in ALL if j % BAND < 7)


class Branch(NamedTuple):
    feature: int
    boundary: int
    lo: int
    hi: int


@dataclass(frozen=True, slots=True)
class Tree:
    root: int
    nodes: tuple[Branch, ...]

    def walk(self, code: Code) -> tuple[int, list[Branch]]:
        i = self.root
        gates = []
        while i >= 0:
            node = self.nodes[i]
            gates.append(node)
            i = node.lo if code[node.feature] <= node.boundary else node.hi
        return ~i, gates

    def possibilities(self, code: Code, missing: int) -> int:
        """Overapproximate possible words by allowing both sides of an unavailable test."""
        stack = [self.root]
        votes = 0
        while stack:
            i = stack.pop()
            if i < 0:
                votes |= 1 << ~i
            else:
                gate = self.nodes[i]
                if missing >> (gate.feature // BAND) & 1:
                    stack.extend((gate.lo, gate.hi))
                else:
                    stack.append(gate.lo if code[gate.feature] <= gate.boundary else gate.hi)
        return votes


def cut(
    x: list[Code], y: list[int], items: list[int], counts: list[int], features: list[int]
) -> tuple[int, int] | None:
    """Exact CART split search. Compare rational gains by cross multiplication."""
    n = len(items)
    total = sum(k * k for k in counts)
    score, den = total, n
    best = None
    for col in features:
        lo = [0] * len(counts)
        hi = counts.copy()
        low, high = 0, total
        rows = sorted((x[j][col], y[j]) for j in items)
        for i in range(1, n):
            v, label = rows[i - 1]
            low += 2 * lo[label] + 1
            high += 1 - 2 * hi[label]
            lo[label] += 1
            hi[label] -= 1
            nxt = rows[i][0]
            if v == nxt:
                continue
            a = low * (n - i) + high * i
            b = i * (n - i)
            if a * den > score * b:
                best = col, (v + nxt) // 2
                score, den = a, b
    return best


def train(
    groups: list[list[int]], x: list[Code], y: list[int], columns: tuple[int, ...], seed: int
) -> Tree:
    rng = Random(337001 + seed)
    nodes = []

    def grow(items: list[int], depth: int) -> int:
        counts = [0] * len(groups)
        for j in items:
            counts[y[j]] += 1
        leader = counts.index(max(counts))
        if counts[leader] == len(items) or depth == DEPTH:
            return ~leader
        cols = rng.sample(columns, 6)
        choice = cut(x, y, items, counts, cols)
        if choice is None:
            choice = cut(x, y, items, counts, [j for j in columns if j not in cols])
        if choice is None:
            return ~leader
        col, bound = choice
        left = [i for i in items if x[i][col] <= bound]
        right = [i for i in items if x[i][col] > bound]
        lo = grow(left, depth + 1)
        hi = grow(right, depth + 1)
        if lo == hi:
            return lo
        nodes.append(Branch(col, bound, lo, hi))
        return len(nodes) - 1

    sample = []
    for g in groups:
        sample.extend(rng.sample(g, len(g) - len(g) // 5) if seed else g)
    at = grow(sample, 0)
    return Tree(at, tuple(nodes))


@dataclass(frozen=True, slots=True)
class Ballot:
    label: str | None
    votes: tuple[int, ...]
    certain: int
    rival: int


@dataclass(frozen=True, slots=True)
class Forest:
    words: tuple[str, ...]
    trees: tuple[Tree, ...]

    @classmethod
    def fit(cls, memory: Examples, *, portable: bool = False) -> Forest:
        if not memory:
            return cls((), ())
        if len(memory) > CAP * PER_WORD or any(not word_ok(w) for w, _ in memory):
            raise ValueError("invalid training examples")
        words = tuple(dict.fromkeys(w for w, _ in memory))
        x = [checked(c) for _, c in memory]
        y = [words.index(w) for w, _ in memory]
        groups = [[i for i, k in enumerate(y) if k == j] for j in range(len(words))]
        if len(groups) > CAP or max(map(len, groups)) > PER_WORD:
            raise ValueError("word memory at capacity")
        columns = PORTABLE if portable else ALL
        return cls(words, tuple(train(groups, x, y, columns, i) for i in range(VOTERS)))

    def vote(self, code: Code) -> Ballot:
        checked(code)
        if not self.trees:
            return Ballot(None, (), 0, 0)
        counts = [0] * len(self.words)
        for tree in self.trees:
            index = tree.root
            while index >= 0:
                node = tree.nodes[index]
                index = node.lo if code[node.feature] <= node.boundary else node.hi
            counts[~index] += 1
        leader = counts.index(max(counts))
        best = counts[leader]
        runner = max((v for k, v in enumerate(counts) if k != leader), default=0)
        return Ballot(self.words[leader] if best > runner else None, tuple(counts), best, runner)

    def without(self, code: Code, missing: int) -> str | None:
        """A word here must remain the unique plurality for all completions."""
        checked(code)
        if type(missing) is not int or not 0 <= missing <= 7:
            raise ValueError("unknown sensor")
        lo = [0] * len(self.words)
        hi = lo.copy()
        for tree in self.trees:
            mask = tree.possibilities(code, missing)
            if mask.bit_count() == 1:
                lo[mask.bit_length() - 1] += 1
            while mask:
                bit = mask & -mask
                hi[bit.bit_length() - 1] += 1
                mask ^= bit
        for j, count in enumerate(lo):
            if count and all(count > v for i, v in enumerate(hi) if j != i):
                return self.words[j]
        return None
