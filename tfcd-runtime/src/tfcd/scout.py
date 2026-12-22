"""Acquire one label after a complete block. A missing label never becomes a class."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from .field import word_ok
from .grove import CAP, CHUNK, PER_WORD, VOTERS, Ballot, Examples, Forest
from .landmarks import Anchors
from .movement import BAND, Code, checked


def order(values: Examples) -> Examples:
    sizes = Counter(k for k, _ in values)
    if (
        len(sizes) > CAP
        or max(sizes.values(), default=0) > PER_WORD
        or any(not word_ok(w) for w in sizes)
    ):
        raise ValueError("movement word budget exceeded")
    for _, row in values:
        checked(row)
    return values


def add(values: Examples, label: str, features: Code) -> Examples:
    if not word_ok(label):
        raise ValueError("invalid motion name")
    matches = [i for i, r in enumerate(values) if r[0] == label]
    if len(matches) == PER_WORD:
        pos = matches[0]
        values = values[:pos] + values[pos + 1 :]
    return order((*values, (label, checked(features))))


def combine(donors: Examples, local: Examples) -> Examples:
    """Keep the original bank separate, and withdraw four examples per local lesson."""
    counts = Counter(k for k, _ in local)
    seen = Counter[str]()
    rows = []
    for word, value in donors:
        seen[word] += 1
        if seen[word] <= PER_WORD - 4 * counts[word]:
            rows.append((word, value))
    return order(tuple(rows) + local)


def coordinates(code: Code) -> Code:
    """Coarse values for query selection. Training keeps exact quantities."""

    def logbin(value: int) -> int:
        n = value + 16
        e = n.bit_length() - 1
        return 8 * e + ((8 * n) >> e) - 8

    return tuple(c // 32 if j % BAND >= 7 else logbin(c) for j, c in enumerate(code))


def separation(a: Code, b: Code) -> int:
    return sum(abs(i - j) for i, j in zip(a, b, strict=True))


class Receipt(NamedTuple):
    slot: int
    novelty: int
    spread: int
    votes: int
    score: int


@dataclass(frozen=True, slots=True)
class Choice:
    code: Code
    outcome: Ballot
    at_ns: int


def choose(batch: tuple[Choice, ...], local: Examples) -> Receipt:
    if len(batch) != CHUNK:
        raise ValueError("need a full block of observations")
    recent = [coordinates(checked(item.code)) for item in batch]
    old = [coordinates(c) for _, c in local]
    results = []
    for i, point in enumerate(recent):
        near = sorted(separation(point, z) for k, z in enumerate(recent) if k != i)
        spread = sum(near[:4]) // 4
        novelty = min((separation(point, z) for z in old), default=0)
        v = batch[i].outcome
        gap = v.certain - v.rival
        score = ((novelty + 90) * (2 * VOTERS - gap) * 1024) // (90 + spread)
        results.append(Receipt(i, novelty, spread, gap, score))
    return max(results, key=lambda r: r.score)


@dataclass(frozen=True, slots=True)
class Teacher:
    donors: Examples = ()
    landmarks: Anchors | None = None

    def __post_init__(self) -> None:
        order(self.donors)

    def values(self, features: Code) -> Code:
        return self.landmarks.transform(features) if self.landmarks else checked(features)


@dataclass(frozen=True, slots=True)
class Reader:
    teacher: Teacher
    lessons: Examples
    forest: Forest

    @classmethod
    def build(cls, teacher: Teacher, lessons: Examples = ()) -> Reader:
        order(lessons)
        if len({w for w, _ in teacher.donors + lessons}) > CAP:
            raise ValueError("too many distinct words")
        current = combine(teacher.donors, lessons)
        return cls(teacher, lessons, Forest.fit(current))

    def observe(self, measurements: Code, at_ns: int) -> Choice:
        code = self.teacher.values(measurements)
        return Choice(code, self.forest.vote(code), at_ns)

    def learned(self, choice: Choice, name: str) -> Reader:
        if choice.outcome != self.forest.vote(choice.code):
            raise ValueError("prediction belongs to a different teaching round")
        return self.build(self.teacher, add(self.lessons, name, choice.code))
