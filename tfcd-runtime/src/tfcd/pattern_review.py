"""Cross-check a finite set of meanings without amending the teacher's answers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

from .patterns import POSITIONS, Meaning, Split, catalogue, matrix


class Review(NamedTuple):
    exact: Meaning
    near: Meaning
    asked: frozenset[str]

    @classmethod
    def fit(cls, answers: Iterable[tuple[str, bool]]) -> Review:
        zero = (1 << len(catalogue())) - 1
        one = 0
        asked: set[str] = set()
        for key, answer in answers:
            if key not in POSITIONS or type(answer) is not bool or key in asked:
                raise ValueError("one answer per distinct observation required")
            agree = matrix()[key] if answer else ~matrix()[key]
            # Matching candidates preserve the number of errors, a mismatch adds one.
            one = (one & agree) | (zero & ~agree)
            zero &= agree
            asked.add(key)
        return cls(Meaning(zero), Meaning(zero | one), frozenset(asked))

    def ask(self, pool: Iterable[str]) -> Split | None:
        remaining = tuple(key for key in pool if key not in self.asked)
        if self.exact.count > 1 and (q := self.exact.ask(remaining)):
            return q
        return self.near.ask(remaining) if self.near.count > 1 else None

    def checking(self, q: Split) -> bool:
        return self.exact.read(q.key) is not None or not self.exact.possible
