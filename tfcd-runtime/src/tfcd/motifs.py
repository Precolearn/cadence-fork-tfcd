"""A provisional name for a repeated relation must earn support on later observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, NamedTuple, Self

from .analogy import CONTEXTS, DEPTH, suffixes
from .blend import Vector
from .patterns import ALPHABET, POSITIONS, shape
from .rhythm import number

EXAMPLES = 16
CHECKS = 8
HOME = "local"
AWAY = "import"
FORMS = frozenset(POSITIONS)


def token(items: Vector) -> int:
    x = 0
    for y in items:
        x = 8 * x + y
    return x


def concrete(index: int, width: int) -> Vector:
    number(index, 8**width - 1)
    return tuple((index >> (3 * i)) & 7 for i in reversed(range(width)))


class Update(NamedTuple):
    name: str
    event: str
    actual: str
    tested: int
    correct: int


class Turn(NamedTuple):
    prediction: str | None
    actual: str | None
    changes: tuple[Update, ...]


@dataclass(slots=True)
class Claim:
    """The examples rotate; the two creation witnesses remain until withdrawal."""

    cases: tuple[int, ...] = ()
    rule: str = ""
    born: int = 0
    witnesses: tuple[int, ...] = ()
    tests: tuple[bool, ...] = ()
    latest: int = 0

    @property
    def ready(self) -> bool:
        return len(self.tests) >= 4 and self.tests[-1] and 4 * sum(self.tests) >= 3 * len(self.tests)

    @property
    def invalid(self) -> bool:
        return (len(self.tests) >= 3 and not any(self.tests[-3:])) or (
            len(self.tests) >= 6 and sum(self.tests) * 2 < len(self.tests)
        )

    @property
    def origin(self) -> str:
        return (HOME if self.born else AWAY) if self.rule else ""

    def offer(self, prefix: str) -> tuple[str, tuple[int, ...]] | None:
        if len(self.cases) < 8:
            return None
        variants = [shape(concrete(item, len(prefix) + 1)) for item in self.cases]
        key, freq = Counter(variants).most_common(1)[0]
        if 4 * freq < 3 * len(variants):
            return None
        proof = tuple(
            dict.fromkeys(code for code, k in zip(self.cases, variants, strict=True) if k == key)
        )
        if len(proof) < 2:
            return None
        return key, proof[:2]

    def observe(self, clock: int, items: Vector) -> Update | None:
        actual = shape(items)
        self.latest = clock
        self.cases = (*self.cases[1 - EXAMPLES :], token(items))
        if not self.rule:
            offer = self.offer(actual[:-1])
            if offer is None:
                return None
            self.rule, self.witnesses = offer
            self.born = clock
            return Update(self.rule, "proposed", actual, 0, 0)
        before = self.ready
        self.tests = (*self.tests[1 - CHECKS :], actual == self.rule)
        if self.invalid:
            kind = "withdrawn"
        elif not before and self.ready:
            kind = "enabled"
        elif before and not self.ready:
            kind = "suspended"
        else:
            return None
        return Update(self.rule, kind, actual, len(self.tests), sum(self.tests))

    def pack(self) -> list[Any]:
        return [
            list(self.cases),
            self.rule,
            self.born,
            list(self.witnesses),
            len(self.tests),
            self.latest,
        ]

    @classmethod
    def read(cls, key: str, row: list[Any], total: int, imported: frozenset[str]) -> Self:
        observed, word, born, proof, checks, tick = row
        number(tick, total)
        number(born, tick)
        number(checks, min(CHECKS, tick - born))
        if (
            type(proof) is not list
            or type(observed) is not list
            or not isinstance(word, str)
            or len(observed) > min(EXAMPLES, tick)
            or checks > len(observed)
            or (word and (word not in FORMS or word[:-1] != key))
            or (not word and (checks or born or proof or not observed))
            or (born and (len(proof) != 2 or proof[0] == proof[1] or born < 8))
            or (not born and word and (proof or word not in imported))
            or (not tick and (observed or not word))
        ):
            raise ValueError("unsupported hypothesis")
        width = len(key) + 1
        for code in proof:
            if shape(concrete(code, width)) != word:
                raise ValueError("misattributed witness")
        cases = tuple(shape(concrete(code, width)) for code in observed)
        if any(x[:-1] != key for x in cases):
            raise ValueError("wrong context")
        tests = tuple(value == word for value in cases[len(cases) - checks :])
        claim = cls(tuple(observed), word, born, tuple(proof), tests, tick)
        if (
            claim.invalid
            or (not word and claim.offer(key))
            or (word and not born and min(CHECKS, len(observed)) != checks)
        ):
            raise ValueError("impossible review state")
        if born and checks < CHECKS:
            cut = len(observed) - checks
            if cut < 8 or (tick == born) != (not checks):
                raise ValueError("missing formation evidence")
            if len(observed) < EXAMPLES or not checks:
                match = cls(tuple(observed[:cut])).offer(key)
                if match != (word, tuple(proof)):
                    raise ValueError("wrong formation evidence")
        if claim.pack() != row:
            raise ValueError("invalid evidence")
        return claim


class Motifs:
    def __init__(self, *, imported: tuple[str, ...] = ()) -> None:
        if (
            len(imported) > len(CONTEXTS)
            or any(s not in FORMS for s in imported)
            or len({s[:-1] for s in imported}) != len(imported)
        ):
            raise ValueError("conflicting imported claims")
        self.imported = frozenset(imported)
        self.rows = {s[:-1]: Claim(rule=s) for s in imported}
        self.total = 0
        self.tail: Vector = ()

    def qualified(self) -> tuple[str, ...]:
        return tuple(sorted(v.rule for v in self.rows.values() if v.ready))

    def predict(self) -> str | None:
        result = None
        for frame in suffixes(self.tail):
            row = self.rows.get(frame.key)
            if row and row.ready:
                result = row.rule
        return result

    def push(self, y: int, *, start: bool = False) -> Turn:
        number(y, 7)
        if type(start) is not bool or (not start and self.tail and self.tail[-1] == y):
            raise ValueError("expected a confirmed transition")
        self.total = number(self.total + 1)
        if start:
            self.tail = ()
        guess = self.predict()
        actual = shape((*self.tail[1 - len(guess) :], y)) if guess else None
        events = []
        for frame in suffixes(self.tail):
            key = frame.key
            row = self.rows.get(key)
            if row is None:
                row = Claim()
                self.rows[key] = row
            update = row.observe(self.total, (*self.tail[-len(key) :], y))
            if update:
                events.append(update)
                if update.event == "withdrawn":
                    del self.rows[key]
        self.tail = (*self.tail[1 - DEPTH :], y)
        return Turn(guess, actual, tuple(events))

    def pack(self) -> dict[str, Any]:
        return dict(
            schema="tfcd.motifs.v1",
            total=self.total,
            tail=list(self.tail),
            imported=sorted(self.imported),
            rows={k: v.pack() for k, v in sorted(self.rows.items())},
        )

    @classmethod
    def read(cls, data: dict[str, Any]) -> Self:
        out = cls(imported=tuple(data["imported"]))
        out.total = number(data["total"])
        out.tail = tuple(number(y, 7) for y in data["tail"])
        if (
            len(out.tail) > min(DEPTH, out.total)
            or bool(out.tail) != bool(out.total)
            or (len(out.tail) >= 2 and any(x == y for x, y in pairwise(out.tail)))
            or not isinstance(data["rows"], dict)
            or not set(data["rows"]).issubset(CONTEXTS)
        ):
            raise ValueError("invalid discovery history")
        out.rows = {k: Claim.read(k, v, out.total, out.imported) for k, v in data["rows"].items()}
        if out.pack() != data:
            raise ValueError("changed discoveries")
        return out


def relation(prefix: Vector, rule: str) -> tuple[int, ...]:
    """Possible concrete completions of a recognized order."""
    if rule not in FORMS or len(prefix) != len(rule) - 1:
        raise ValueError("a matching prefix is required")
    for value in prefix:
        number(value, 7)
    front = next(v for v in suffixes(prefix) if len(v.key) == len(prefix))
    if prefix[0] == prefix[1] or front.key != rule[:-1]:
        raise ValueError("the example does not match")
    idx = ALPHABET.index(rule[-1])
    if idx < len(front.binding):
        return (front.binding[idx],)
    return tuple(x for x in range(8) if x not in prefix)
