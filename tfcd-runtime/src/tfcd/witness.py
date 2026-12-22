"""Obtain fresh feasibility and impossibility certificates using bounded bench tests.

A positive certificate is an observed derivation from the empty set. A
negative certificate is a set of lamps without a possible first production,
even if all other allowed inputs were present. The latter needs monotonicity.
The learner never receives a simulator object or station wiring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .materials import compose
from .recipes import ACCEPT, ALL, COUNT, INDEXES, SLOTS, Notebook, integer, members
from .workshop import Workshop

LIMIT = 8


@dataclass(frozen=True, slots=True)
class Goal:
    name: str
    lamp: int
    forbidden: int

    def __post_init__(self) -> None:
        integer(self.lamp, COUNT - 1)
        if integer(self.forbidden, ALL).bit_count() > 1:
            raise ValueError("only one absent material is supported")


def parse(work: Workshop, text: str) -> Goal | None:
    if not isinstance(text, str) or len(text) > 96:
        raise ValueError("short question required")
    q = "".join(text.strip().rstrip("？?。").split()).removeprefix("工坊")
    how = re.fullmatch(r"(?:怎麼做|如何取得|製作|做法)([一-鿿]{1,10})", q)
    lack = re.fullmatch(
        r"(?:如果)?(?:沒有|拿掉)([一-鿿]{1,10}?)(?:還)?能(?:做|取得)([一-鿿]{1,10}?)(?:嗎)?", q
    )
    word = how[1] if how else (lack[2] if lack else "")
    for name, page in work.pages.items():
        labels = page.names
        if page.book.calibrated and word in labels and (not lack or lack[1] in labels):
            return Goal(name, labels.index(word), 1 << labels.index(lack[1]) if lack else 0)
    return None


@dataclass(frozen=True, slots=True)
class Reading:
    lamp: int
    mask: int
    ok: bool

    def __post_init__(self) -> None:
        if (integer(self.mask, ALL) >> integer(self.lamp, COUNT - 1)) & 1 or type(self.ok) is not bool:
            raise ValueError("invalid isolated observation")


@dataclass(frozen=True, slots=True)
class Finding:
    tag: str
    steps: tuple[int, ...] = ()
    excluded: int = 0

    def needs(self, goal: Goal) -> tuple[Reading, ...]:
        target = 1 << goal.lamp
        if self.tag == "yes":
            if not self.steps or len(self.steps) > COUNT or self.steps[-1] != goal.lamp or self.excluded:
                raise ValueError("not a derivation")
            stock = 0
            chain = []
            for i in self.steps:
                integer(i, COUNT - 1)
                if (stock | goal.forbidden) & (1 << i):
                    raise ValueError("unavailable or repeated effect")
                chain.append(Reading(i, stock, True))
                stock |= 1 << i
            return tuple(chain)
        if self.tag == "no":
            if self.steps:
                raise ValueError("conflicting proof")
            if target & goal.forbidden:
                if self.excluded:
                    raise ValueError("unnecessary cut")
                return ()
            cut = integer(self.excluded, ALL)
            if cut & goal.forbidden or not cut & target:
                raise ValueError("inadmissible cut")
            maximum = ALL & ~(cut | goal.forbidden)
            return tuple(Reading(i, maximum, False) for i in members(cut))
        if self.tag != "unknown" or self.steps or self.excluded:
            raise ValueError("unsupported answer")
        return ()

    def substantiated(self, goal: Goal, samples: tuple[Reading, ...]) -> bool:
        if len(samples) > LIMIT or len({(v.lamp, v.mask) for v in samples}) != len(samples):
            raise ValueError("excessive or repeated trials")
        return all(w in samples for w in self.needs(goal))


def recommend(book: Notebook, goal: Goal) -> Finding:
    if not book.calibrated:
        raise ValueError("observe names first")
    if (1 << goal.lamp) & goal.forbidden:
        return Finding("no")
    local = tuple(book.at(k).choices for k in SLOTS)
    for speculative in (False, True):
        route = compose(local, goal.lamp, blocked=goal.forbidden, optimistic=speculative)
        if route is not None:
            return Finding("yes", steps=route.steps)
    # With no optimistic derivation, the unreachable lamps themselves form
    # one valid cut. Search smaller ones first. Complexity is bounded by 2^8.
    for cut in INDEXES:
        if cut & goal.forbidden or not cut & (1 << goal.lamp):
            continue
        outside = ALL & ~(cut | goal.forbidden)
        if all(not local[k] & ACCEPT[outside] for k in members(cut)):
            return Finding("no", excluded=cut)
    raise ValueError("no separating cut")


def next_test(book: Notebook, goal: Goal, samples: tuple[Reading, ...]) -> Finding | Reading:
    proposal = recommend(book, goal)
    if proposal.substantiated(goal, samples):
        return proposal
    if len(samples) == LIMIT:
        return Finding("unknown")
    probe = next(w for w in proposal.needs(goal) if w not in samples)
    if any((old.lamp, old.mask) == (probe.lamp, probe.mask) for old in samples):
        # This would require incompatible test results or a premise that
        # disappeared while answering. Do not use the cached conclusion.
        return Finding("unknown")
    return probe
