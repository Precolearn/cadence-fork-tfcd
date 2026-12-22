"""Choose demonstrations before any meanings have been supplied."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .induction import Move
from .phrases import DIRECTIONS, MAX_MODELS, MAX_NOUNS, MAX_OPS, PATTERNS, Grammar, symbol

ORDERS = tuple(itertools.chain.from_iterable(PATTERNS.values()))
Answer = tuple[Move, ...]


def vocabulary(text: str, limit: int) -> tuple[str, ...]:
    if not isinstance(text, str) or len(text) > 64:
        raise ValueError("expected names separated by spaces")
    names = tuple(sorted(symbol(w) for w in text.lower().split()))
    if not 1 <= len(names) <= limit or len(set(names)) != len(names):
        raise ValueError("invalid list size or duplicate token")
    return names


@dataclass(frozen=True, slots=True)
class Question:
    sentence: str
    outcomes: int
    worst: int
    squared: int
    steps: int

    def order(self) -> tuple[int, int, int, str]:
        return self.worst, self.squared, self.steps, self.sentence


@dataclass(frozen=True, slots=True)
class Interview:
    possibilities: int
    questions: tuple[Question, ...]
    overloaded: int

    @property
    def best(self) -> Question | None:
        return self.questions[0] if self.questions else None

    def summary(self) -> dict[str, Any]:
        return dict(
            possibilities=self.possibilities,
            distinct=len(self.questions),
            overloaded=self.overloaded,
            question=asdict(self.best) if self.best else None,
            physical_authority=False,
        )


def partition(grammar: Grammar, a: str, op: str, b: str) -> Counter[Answer]:
    """Extend only the missing variables in the question. Repeated names share one variable."""
    # When a new operation is queried, identical noun pairs in the known models
    # have the same set of extensions. Count them before enumerating the patterns.
    pairs: Counter[tuple[Move, Move, tuple[int, ...]]] = Counter()
    for model in grammar.families:
        left = (model.nouns[a],) if a in model.nouns else DIRECTIONS
        right = (model.nouns[b],) if b in model.nouns else DIRECTIONS
        for x in left:
            for y in (x,) if a == b else right:
                options = model.ops.get(op, ((),))
                weight = model.size // len(options)
                for pattern in options:
                    pairs[x, y, pattern] += weight
    groups: Counter[Answer] = Counter()
    for (x, y, known), multiplicity in pairs.items():
        for seq in (known,) if known else ORDERS:
            groups[tuple((x, y)[i] for i in seq)] += multiplicity
    return groups


def ask(grammar: Grammar, nouns: str, operators: str, *, explicit_limit: bool = False) -> Interview:
    """All consistent assignments have the same weight, including previously unheard signs."""
    words = vocabulary(nouns, 4)
    joins = vocabulary(operators, 3)
    first = grammar.models[0]
    n = set(words) | set(first.nouns)
    o = set(joins) | set(first.ops)
    if n & o or len(n) > MAX_NOUNS or len(o) > MAX_OPS:
        raise ValueError("incompatible roles or symbol capacity")
    total = (
        len(grammar.models)
        * len(DIRECTIONS) ** (len(n) - len(first.nouns))
        * len(ORDERS) ** (len(o) - len(first.ops))
    )
    questions = []
    overloaded = 0
    for a, op, b in itertools.product(words, joins, words):
        buckets = partition(grammar, a, op, b)
        if len(buckets) == 1:
            continue
        if (explicit_limit or not grammar.shared) and max(buckets.values()) > MAX_MODELS:
            overloaded += 1
            continue
        factor, rem = divmod(total, sum(buckets.values()))
        if rem:
            raise ArithmeticError("coverage mismatch")
        questions.append(
            Question(
                f"{a} {op} {b}",
                len(buckets),
                max(buckets.values()) * factor,
                sum(k * k for k in buckets.values()) * factor**2,
                sum(len(answer) * count for answer, count in buckets.items()) * factor,
            )
        )
    return Interview(total, tuple(sorted(questions, key=Question.order)), overloaded)
