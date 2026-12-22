"""A bounded forager. The learner sees only candidate signals, route cost and realised intake.

No access to the simulator's objective, phase, seed, next observation, or future
reward. The resource unit belongs entirely to this simulated control problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .comparisons import ALL, Pair, unpack
from .invention import ANY, Votes, counts, formula, indices, scalar

ARCHIVES = 4
CAP = 24
MAX_LEVEL = 64
INITIAL = 32
RESERVE = 12
SUN = 4
GAIN = (4, 10, 0)
POLICIES = ("active", "uniform", "cheap", "local", "forget", "fixed", "greedy", "dense")


def number(x: object, minimum: int = 0, maximum: int = (1 << 55)) -> int:
    if type(x) is not int or not minimum <= x <= maximum:
        raise ValueError("invalid foraging record")
    return x


def split(pair: Pair, mask: int, *, dense: bool = False) -> Votes:
    if dense or mask.bit_count() > 12:
        a, b, c = counts(pair)
        return a & mask, b & mask, c & mask
    # In familiar states avoid scoring every rule in the grammar.
    sides = [0, 0, 0]
    for i in indices(mask):
        a, b = scalar(pair.left, i), scalar(pair.right, i)
        if i % 2:
            a, b = b, a
        sides[0 if a == b else 1 if a > b else 2] |= 1 << i
    return sides[0], sides[1], sides[2]


@dataclass(frozen=True)
class Idea:
    mask: int = ANY
    support: int = 0
    evidence: tuple[tuple[Pair, int], ...] = ()

    def add(self, pair: Pair, winner: int, *, dense: bool = False) -> Idea | None:
        current = split(pair, self.mask, dense=dense)[winner]
        if not current:
            return None
        if current == self.mask:
            return Idea(self.mask, self.support + 1, self.evidence)
        rows = (*self.evidence, (pair, winner))
        if len(rows) > CAP:
            rows = rows[-CAP:]
            current = ANY
            for sample, y in rows:
                current &= counts(sample)[y]
        return Idea(current, self.support + 1, rows)

    def pack(self) -> list[Any]:
        return [self.support, [[*p.pack(), a] for p, a in self.evidence], f"{self.mask:x}"]

    @classmethod
    def read(cls, raw: object) -> Idea:
        if (
            not isinstance(raw, list)
            or len(raw) != 3
            or not isinstance(raw[1], list)
            or len(raw[1]) > CAP
        ):
            raise ValueError("invalid foraging concept")
        mask = ANY
        stream = []
        for entry in raw[1]:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError("missing sensory witness")
            a, b, y = entry
            p = Pair(unpack(a), unpack(b))
            mask &= counts(p)[number(y, 0, 2)]
            stream.append((p, y))
        if not mask or raw[2] != f"{mask:x}":
            raise ValueError("foraging concept disagrees with evidence")
        return cls(mask, number(raw[0], len(stream)), tuple(stream))


@dataclass(frozen=True)
class Term:
    serial: int
    until: int
    idea: Idea


@dataclass(frozen=True)
class Preference:
    active: Idea = Idea()
    memories: tuple[Term, ...] = ()
    changes: int = 0
    serial: int = 0

    def recall(self) -> Term | None:
        if self.active.support < 2:
            return None
        compatible = [t for t in self.memories if t.idea.mask & self.active.mask]
        return compatible[0] if len(compatible) == 1 else None

    def focus(self, policy: str) -> int:
        if policy not in POLICIES:
            raise ValueError("unknown foraging policy")
        mask = self.active.mask
        recalled = self.recall()
        if policy not in ("forget", "local") and recalled:
            mask &= recalled.idea.mask
        # Prefer simple hypotheses until a contradiction forces expansion.
        return mask & ALL or (ALL if policy == "fixed" else mask)

    def observe(
        self, pair: Pair, side: int, intake: int, when: int, *, policy: str = "active"
    ) -> Preference:
        number(side, 1, 2)
        if type(intake) is not int or intake not in GAIN:
            raise ValueError("invalid intake")
        # It knows the reward convention but not the hidden comparison.
        result = 0 if intake == GAIN[0] else side if intake == GAIN[1] else 3 - side
        following = self.active.add(pair, result, dense=policy == "dense")
        bank = self.memories
        serial = self.serial
        changes = self.changes
        if following is None:
            if self.active.support >= 6 and policy not in ("local", "forget"):
                previous = next((t for t in bank if t.idea.mask & self.active.mask), None)
                remember = self.active
                if previous:
                    key = previous.serial
                    # An older compatible hypothesis remains replayable. A merge
                    # can only narrow it if the joint evidence is consistent.
                    for p, a in previous.idea.evidence:
                        merged = remember.add(p, a)
                        if merged is None:
                            break
                        remember = merged
                    remember = Idea(
                        remember.mask, self.active.support + previous.idea.support, remember.evidence
                    )
                else:
                    serial += 1
                    key = serial
                retained = tuple(t for t in bank if t.serial != key)
                bank = (Term(key, when - 1, remember), *retained)[:ARCHIVES]
            changes += 1
            following = Idea().add(pair, result)
            if following is None:
                # A nonsensical reward (e.g. unequal outcomes on identical
                # curves) does not manufacture a new rule.
                following = Idea()
        return Preference(following, bank, changes, serial)

    def pack(self) -> list[Any]:
        return [
            self.active.pack(),
            [[m.serial, m.until, m.idea.pack()] for m in self.memories],
            self.changes,
            self.serial,
        ]

    @classmethod
    def read(cls, raw: object, turn: int) -> Preference:
        if (
            not isinstance(raw, list)
            or len(raw) != 4
            or not isinstance(raw[1], list)
            or len(raw[1]) > ARCHIVES
        ):
            raise ValueError("invalid foraging archive")
        changes = number(raw[2], 0, turn)
        serial = number(raw[3], 0, changes)
        current = Idea.read(raw[0])
        records = []
        bound = turn
        seen = set()
        for item in raw[1]:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("bad old term")
            j = number(item[0], 1, serial)
            bound = number(item[1], 1, bound - 1)
            term = Idea.read(item[2])
            if j in seen or not 6 <= term.support <= bound:
                raise ValueError("bad accumulated support")
            seen.add(j)
            records.append(Term(j, bound, term))
        if current.support + sum(t.idea.support for t in records) > turn:
            raise ValueError("more answers than visits")
        return cls(current, tuple(records), changes, serial)


@dataclass(frozen=True)
class Decision:
    option: int
    side: int
    votes: Votes
    focus: int
    motive: str
    examined: int
    dense: int

    @property
    def consensus(self) -> bool:
        return max(self.votes) == self.focus.bit_count()

    @property
    def example(self) -> str:
        return formula((self.focus & -self.focus).bit_length() - 1)


def choose(
    brain: Preference,
    pairs: tuple[Pair, ...],
    costs: tuple[int, int],
    level: int,
    *,
    policy: str = "active",
    random: tuple[int, int] = (0, 1),
) -> Decision:
    """Choose an offer and destination without sampling the outcome."""
    if not 1 <= len(pairs) <= 8 or not all(1 <= n <= 8 for n in costs):
        raise ValueError("expected a reachable pair of foraging sites")
    number(level, RESERVE, MAX_LEVEL)
    mask = brain.focus(policy)
    alive = mask.bit_count()
    dense = alive > 12 or policy == "dense"
    if policy in ("uniform", "cheap"):
        i = number(random[0], 0, len(pairs) - 1)
        side = number(random[1], 1, 2)
        if policy == "cheap" and costs[0] != costs[1]:
            side = 1 if costs[0] < costs[1] else 2
        row = split(pairs[i], mask)
        votes = (row[0].bit_count(), row[1].bit_count(), row[2].bit_count())
        return Decision(
            i, side, votes, mask, "隨機抽取" if policy == "uniform" else "優先走短路", 1, int(dense)
        )
    curious = level >= 24 and alive > 1 and policy != "greedy"
    ranked: list[tuple[tuple[int, ...], int, int, Votes]] = []
    for i, p in enumerate(pairs):
        a, b, c = split(p, mask, dense=dense)
        scores = (a.bit_count(), b.bit_count(), c.bit_count())
        uncertainty = alive * alive - sum(k * k for k in scores)
        for side in (1, 2):
            travel = costs[side - 1]
            estimate = GAIN[1] * scores[side] + GAIN[0] * scores[0] - (3 + travel) * alive
            merit = estimate * alive + (8 if curious else 0) * uncertainty
            ranked.append(((-merit, -uncertainty, travel, i, side), i, side, scores))
        if (
            policy != "dense"
            and alive == 1
            and any(scores[j] == 1 and costs[j - 1] == min(costs) for j in (1, 2))
        ):
            break
    _, k, side, votes = min(ranked)
    motive = (
        "查清分歧" if curious and max(votes) < alive else "保留資源" if level < 24 else "依先前經驗補給"
    )
    return Decision(k, side, votes, mask, motive, i + 1, (i + 1) * int(dense))
