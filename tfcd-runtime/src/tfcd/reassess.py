"""Preserve verified facts across an uncertain change and two short unreliable windows.

Possible histories share bitsets. Neither the joint change point nor the
positions of bad reports are available to the learner. Every call to observe
consumes one room, even when it supplies no admissible outcome.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import NamedTuple

from .door_words import ALL, Lesson, Lexicon, Words, _masks
from .investigation import MARKERS, choose
from .reconfirm import LIMIT, Inquiry
from .successor import Successor

CHANGE = 8
METHODS = ("one", "fixed", "restart", "visible", "turn", "separate")
LOW_BITS = ALL // 15


class Report(NamedTuple):
    seen: int = ALL
    match: int = ALL


def open_directions(bits: int) -> int:
    """Each consecutive group of four bits has the same color meanings."""
    return ((bits | (bits >> 1) | (bits >> 2) | (bits >> 3)) & LOW_BITS) * 15


class Windows(NamedTuple):
    clean: int = ALL
    first_two: int = 0
    first_one: int = 0
    after_first: int = 0
    second_two: int = 0
    second_one: int = 0
    after_second: int = 0

    @property
    def possible(self) -> int:
        bits = 0
        for bucket in self:
            bits |= bucket
        return bits

    def step(self, report: Report) -> Windows:
        seen, match = report
        yes, no = seen & match, seen & ~match
        return Windows(
            self.clean & yes,
            self.clean & no,
            self.first_two & seen,
            (self.first_one & seen) | (self.after_first & yes),
            self.after_first & no,
            self.second_two & seen,
            (self.second_one & seen) | (self.after_second & yes),
        )

    def change(self) -> Windows:
        return Windows(*(open_directions(bits) for bits in self))

    def union(self, other: Windows) -> Windows:
        return Windows(*(a | b for a, b in zip(self, other, strict=True)))


@dataclass(frozen=True, slots=True)
class History:
    fixed: Windows = field(default_factory=Windows)
    changed: Windows = field(default_factory=lambda: Windows(0))

    @property
    def possible(self) -> int:
        return self.fixed.possible | self.changed.possible

    def append(self, report: Report, *, may_change: bool) -> History:
        fixed = self.fixed.step(report)
        changed = self.changed.step(report)
        if may_change:
            changed = changed.union(fixed.change())
        return History(fixed, changed)


def constraint(chart: Lexicon, lesson: Lesson | None) -> tuple[Lexicon, Report]:
    if lesson is None:
        return chart, Report()
    full = replace(chart, worlds=ALL)
    visible = full.revise(lesson, reward=False)
    outcome = full.revise(lesson, presence=False)
    return replace(visible, worlds=ALL), Report(visible.worlds, outcome.worlds)


def difference(chart: Lexicon, wanted: Words, world: int) -> int:
    n = world.bit_count()
    if wanted not in chart.links:
        return n * n // 4
    right = (world & _masks()[1][chart.links.index(wanted)]).bit_count()
    return right * (n - right)


def ambiguity(chart: Lexicon, words: Words, wanted: Words) -> int:
    """Expected remaining opposite-direction pairs, scaled by 30 times population."""
    scan, reading = chart.read(words)
    n = chart.worlds.bit_count()
    if reading is None:
        return 30 * n * difference(chart, wanted, chart.worlds)
    rows = _masks()[0]
    total = 0
    for doors in combinations(MARKERS, 4):
        allowed = chart.worlds
        for slot in reading.slots:
            allowed &= sum(rows[slot][i] for i in doors)
        total += allowed.bit_count() * difference(scan, wanted, allowed)
    k = len(reading.slots)
    return total * (30 // math.comb(6 - k, 4 - k))


@dataclass(frozen=True, slots=True)
class Tracker:
    chart: Lexicon = field(default_factory=Lexicon)
    state: History = History()
    pending: tuple[Lesson | None, ...] = ()
    reports: tuple[Report, ...] = ()

    def append(self, lesson: Lesson | None, mode: str) -> Tracker:
        chart, state = self.chart, self.state
        observations: tuple[Lesson | None, ...] = (lesson,)
        if chart.frame is None:
            observations = (*self.pending, lesson)
            prior = chart.initial
            if lesson is None:
                return replace(self, pending=observations)
            future, reading = chart.read(lesson.words)
            if reading is None:
                return replace(self, pending=observations, chart=replace(chart, initial=prior or lesson))
            chart = Lexicon(frame=future.frame)
        reports = list(self.reports)
        for item in observations:
            chart, result = constraint(chart, item)
            reports.append(result)
            early = len(reports) <= CHANGE
            if early and mode == "visible":
                result = Report(result.seen)
            state = state.append(result, may_change=early and mode in ("turn", "separate"))
        return Tracker(replace(chart, worlds=state.possible), state, (), tuple(reports))

    def dwell(self, wanted: Words) -> int | None:
        """Shortest stable suffix sufficient under the one-change model, or unresolved."""
        if self.pending or wanted not in self.chart.links:
            return None
        # With a later possible change, the set of feasible terminal meanings grows.
        # Find the first additional allowed boundary making an alternate direction possible.
        n = len(self.reports)

        def at(end: int) -> int:
            current = History()
            for i, report in enumerate(self.reports):
                current = current.append(report, may_change=i < end)
            return current.possible

        direction = _masks()[1][self.chart.links.index(wanted)]

        def consensus(bits: int) -> bool:
            return bool(bits) and (bits & direction in (0, bits))

        # Empty sets are possible under the constant rule. Search for first feasible window.
        low, high = 0, n
        last = at(n)
        if not last:
            return None
        # A change forced by the observations consumes the sole transition.
        # Then allowing a later boundary need not restore both directions.
        if consensus(last):
            return 0
        while low < high:
            mid = (low + high) // 2
            if at(mid):
                high = mid
            else:
                low = mid + 1
        if not consensus(at(low)):
            return None
        high = n
        while low + 1 < high:
            mid = (low + high) // 2
            if consensus(at(mid)):
                low = mid
            else:
                high = mid
        return n - low


@dataclass(frozen=True, slots=True)
class Review:
    mode: str
    tried: int = 0
    track: Tracker = field(default_factory=Tracker)
    single: Inquiry = field(default_factory=lambda: Inquiry("focus"))

    def __post_init__(self) -> None:
        if self.mode not in METHODS or type(self.tried) is not int or not 0 <= self.tried <= LIMIT:
            raise ValueError("invalid bounded review")

    @property
    def plan(self) -> Lexicon:
        return self.single.plan if self.mode == "one" else self.track.chart

    @property
    def available(self) -> int:
        return self.plan.worlds

    def orientation(self, link: Words) -> bool | None:
        if self.tried <= CHANGE or not self.available:
            return None
        return self.plan.orientation(link)

    def pick(self, prompts: tuple[Words, ...], link: Words) -> int:
        if not self.available or self.tried >= LIMIT or not 1 <= len(prompts) <= 16 or not link:
            raise ValueError("review stopped or invalid alternatives")
        if self.mode == "one":
            return self.single.pick(prompts, link)
        index = list(range(len(prompts)))
        if self.mode == "separate" and self.tried < CHANGE:
            values = [ambiguity(self.plan, p, link) for p in prompts]
            best = min(values)
            index = [i for i, v in enumerate(values) if v == best]
        decision = choose(Successor(state=self.plan), tuple(prompts[i] for i in index), link)
        return index[decision.position]

    def observe(self, lesson: Lesson | None) -> Review:
        if not self.available or self.tried >= LIMIT:
            raise ValueError("review has stopped")
        if lesson is not None:
            lesson.validate()
        count = self.tried + 1
        if self.mode == "one":
            return replace(self, tried=count, single=self.single.observe(lesson))
        track = self.track.append(lesson, self.mode)
        if self.mode == "restart" and count <= CHANGE and (count == CHANGE or not track.chart.worlds):
            track = Tracker()
        return replace(self, tried=count, track=track)
