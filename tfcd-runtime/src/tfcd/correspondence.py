"""Transfer a finite dynamics model by evidence, with independent state and key relabelings.

The only inputs are earlier observations and a partial target map. The engine does not see
simulator names, internal states, the initial target label before the walk, or hidden wiring.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from math import factorial
from typing import NamedTuple

from .play import CAPACITY, Keys, Map
from .rhythm import number

UNKNOWN = -1
LABELS = range(8)
BUTTONS = range(4)
ORDERS = tuple(permutations(BUTTONS))
LIMIT = 6
Partial = tuple[int | None, ...]
Books = tuple[Keys, ...]


def table(observation: Map) -> Keys:
    if len(observation.cells) != CAPACITY or observation.known != CAPACITY:
        raise ValueError("only complete observed graphs may serve as examples")
    return tuple(number(v, 7) for v in observation.cells)


def tree(here: int, cells: Partial) -> tuple[int, Keys, Keys]:
    """One walk has a root from which all seen labels are reachable by observed edges."""
    if len(cells) != CAPACITY:
        raise ValueError("malformed transition graph")
    points = {number(here, 7)}
    rows: list[list[int]] = [[] for _ in LABELS]
    for edge, y in enumerate(cells):
        if y is not None:
            points.update((edge // 4, number(y, 7)))
            rows[edge // 4].append(edge)
    for anchor in sorted(points):
        seen = {anchor}
        queue = [anchor]
        edges = []
        for x in queue:
            for e in rows[x]:
                v = cells[e]
                if v is None:
                    raise ValueError("missing edge")
                edges.append(e)
                if v not in seen:
                    queue.append(v)
                    seen.add(v)
        if seen == points:
            return anchor, tuple(edges), tuple(x for x in LABELS if x not in points)
    raise ValueError("observations do not form a rooted graph")


class Candidate(NamedTuple):
    example: int
    keys: Keys
    encode: Keys
    decode: Keys

    def next_label(self, bank: Books, cell: int) -> int:
        origin = self.encode[cell // 4]
        if origin == UNKNOWN:
            raise ValueError("no local name for this origin")
        return self.decode[bank[self.example][4 * origin + self.keys[cell % 4]]]


def propagate(
    example: int, prior: Keys, keys: Keys, anchor: int, start: int, edges: Keys, observed: Partial
) -> Candidate | None:
    forward = [UNKNOWN] * 8
    reverse = [UNKNOWN] * 8
    forward[anchor] = start
    reverse[start] = anchor
    for cell in edges:
        other = observed[cell]
        if other is None:
            raise ValueError("missing observation")
        dest = prior[4 * forward[cell // 4] + keys[cell % 4]]
        if forward[other] != UNKNOWN:
            if forward[other] != dest:
                return None
        elif reverse[dest] != UNKNOWN:
            return None
        else:
            forward[other] = dest
            reverse[dest] = other
    return Candidate(example, keys, tuple(forward), tuple(reverse))


def support(bank: Books, candidates: tuple[Candidate, ...], missing: Keys, cell: int) -> int:
    """Bit mask of possible results over all bijections extending surviving assignments."""
    labels = sum(1 << x for x in missing)
    x, key = divmod(cell, 4)
    result = 0
    for c in candidates:
        if c.encode[x] != UNKNOWN:
            target = c.next_label(bank, cell)
            result |= labels if target == UNKNOWN else 1 << target
        else:
            for u in LABELS:
                if c.decode[u] != UNKNOWN:
                    continue
                y = bank[c.example][4 * u + c.keys[key]]
                z = c.decode[y]
                if z != UNKNOWN:
                    result |= 1 << z
                elif u == y:
                    result |= 1 << x
                else:
                    result |= labels & ~(1 << x)
        if result == 255:
            break
    return result


class Proposal(NamedTuple):
    keys: Keys
    points: int
    total: int

    def better(self, other: Proposal) -> bool:
        # Compare guaranteed eliminated fractions per press without roundoff.
        a = self.points * other.total * len(other.keys)
        b = other.points * self.total * len(self.keys)
        return a > b or (a == b and (len(self.keys), self.keys) < (len(other.keys), other.keys))


@dataclass(frozen=True, slots=True)
class Belief:
    bank: Books
    at: int
    evidence: Partial
    candidates: tuple[Candidate, ...]
    missing: Keys

    @property
    def families(self) -> Keys:
        return tuple(sorted({c.example for c in self.candidates}))

    @property
    def count(self) -> int:
        return len(self.candidates) * factorial(len(self.missing))

    def options(self, cell: int) -> Keys:
        mask = support(self.bank, self.candidates, self.missing, number(cell, 31))
        return tuple(i for i in LABELS if mask & (1 << i))

    def projection(self) -> Partial:
        combined = list(self.evidence)
        if not self.candidates:
            return self.evidence
        for i, v in enumerate(combined):
            if v is not None:
                continue
            opts = self.options(i)
            if len(opts) == 1:
                combined[i] = opts[0]
        return tuple(combined)

    def gain(self, cell: int) -> tuple[int, int]:
        # For a fresh label, one particular output fixes one of the remaining matches.
        number(cell, 31)
        if not self.candidates:
            return 0, 0
        m = len(self.missing)
        if cell // 4 in self.missing:
            raise ValueError("unreachable probe")
        mass = Counter(c.next_label(self.bank, cell) for c in self.candidates)
        bucket = max(n * factorial(m - int(z == UNKNOWN)) for z, n in mass.items())
        return self.count - bucket, self.count

    def probe(self, maximum: int = 8, *, check: bool = False) -> Proposal | None:
        """Pick the most informative reachable transition, or inspect a predicted one."""
        number(maximum, 8)
        best = None
        book = Map(self.at, list(self.evidence))
        for path in book.origins():
            if len(path.keys) >= maximum:
                break
            for key in BUTTONS:
                i = 4 * path.states[-1] + key
                if self.evidence[i] is not None:
                    continue
                gain, total = self.gain(i)
                if total and not gain and not check:
                    continue
                p = Proposal((*path.keys, key), gain, total or 1)
                if best is None or p.better(best):
                    best = p
        return best


def translate(bank: Books, experience: Map) -> Belief:
    if not 1 <= len(bank) <= LIMIT or any(len(t) != CAPACITY for t in bank):
        raise ValueError("incomplete graph bank")
    for t in bank:
        for v in t:
            number(v, 7)
    return _align(bank, experience.here, tuple(experience.cells))


def _align(bank: Books, here: int, cells: Partial) -> Belief:
    anchor, edges, missing = tree(here, cells)
    candidates = []
    for i, prior in enumerate(bank):
        for keys in ORDERS:
            for x in LABELS:
                possible = propagate(i, prior, keys, anchor, x, edges, cells)
                if possible is not None:
                    candidates.append(possible)
    return Belief(bank, here, cells, tuple(candidates), missing)
