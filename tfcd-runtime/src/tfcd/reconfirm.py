"""Verify the direction of a link in a new, stable context using only local observations.

One complete sighting is a hard constraint. A sequence of outcome bits is
consistent if the disagreements form at most one run, of length at most three.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import NamedTuple

from .door_words import ALL, Lesson, Lexicon, Words, _masks
from .investigation import MARKERS, choose
from .successor import Successor

LIMIT = 24
MODES = ("carry", "learn", "strict", "first", "focus", "split")


class Bands(NamedTuple):
    clean: int = ALL
    one: int = 0
    two: int = 0
    three: int = 0
    past: int = 0

    @property
    def possible(self) -> int:
        return self.clean | self.one | self.two | self.three | self.past

    def step(self, visible: int, agree: int, *, strict: bool = False) -> Bands:
        yes = visible & agree
        no = 0 if strict else visible & ~agree
        return Bands(
            self.clean & yes,
            self.clean & no,
            self.one & no,
            self.two & no,
            (self.one | self.two | self.three | self.past) & yes,
        )


@dataclass(frozen=True, slots=True)
class Evidence:
    chart: Lexicon = field(default_factory=Lexicon)
    bands: Bands = field(default_factory=Bands)

    def __post_init__(self) -> None:
        if (
            not all(type(n) is int and 0 <= n <= ALL for n in self.bands)
            or self.bands.possible != self.chart.worlds
            or sum(n.bit_count() for n in self.bands) != self.chart.worlds.bit_count()
        ):
            raise ValueError("inconsistent evidence")

    def _update(self, lesson: Lesson, strict: bool) -> Evidence:
        full = replace(self.chart, worlds=ALL)
        seen = full.revise(lesson, reward=False)
        result = full.revise(lesson, presence=False)
        next_bands = self.bands.step(seen.worlds, result.worlds, strict=strict)
        return Evidence(replace(seen, worlds=next_bands.possible), next_bands)

    def observe(self, lesson: Lesson | None, *, strict: bool = False) -> Evidence:
        if lesson is None:
            return self
        lesson.validate()
        if not self.chart.worlds:
            raise ValueError("no remaining explanation")
        if self.chart.frame is not None:
            return self._update(lesson, strict)
        read, shape = self.chart.read(lesson.words)
        old = self.chart.initial
        if shape is None:
            return replace(self, chart=replace(self.chart, initial=old or lesson))
        if old is None:
            return self._update(lesson, strict)
        ready = replace(self, chart=replace(self.chart, frame=read.frame, initial=None))
        return ready._update(old, strict)._update(lesson, strict)


class Value(NamedTuple):
    cross: int
    total: int
    requested: bool
    understood: bool


def value(chart: Lexicon, words: Words, link: Words) -> Value:
    """Estimate what one success bit could distinguish before any walls are visible."""
    scan, reading = chart.read(words)
    if reading is None:
        return Value(0, 0, False, False)
    n = chart.worlds.bit_count()
    asks = reading.link >= 0 and scan.links[reading.link] == link
    # Unassigned directions come in pairs within each outcome.
    reverse = _masks()[1][scan.links.index(link)] & chart.worlds if link in scan.links else 0
    r = reverse.bit_count()
    masks = chart.masks(words, MARKERS)
    top = max(b.bit_count() for b in masks.values())
    total = top * (n - top)

    def opposite(b: int) -> int:
        if link not in scan.links:
            return total // 2
        y = (reverse & b).bit_count()
        x = top - y
        return x * (r - y) + y * (n - r - x)

    cross = min(opposite(b) for b in masks.values() if b.bit_count() == top)
    return Value(cross, total, asks, True)


@dataclass(frozen=True, slots=True)
class Inquiry:
    mode: str
    live: Successor = field(default_factory=Successor)
    recent: Evidence = field(default_factory=Evidence)

    def __post_init__(self) -> None:
        if self.mode not in MODES or self.live.method != "adaptive":
            raise ValueError("unknown review policy")

    @property
    def prior(self) -> bool:
        return self.mode in ("carry", "learn")

    @property
    def available(self) -> int:
        return self.live.state.worlds | self.live.near if self.prior else self.recent.chart.worlds

    @property
    def plan(self) -> Lexicon:
        return self.live.choose().model if self.prior else self.recent.chart

    def orientation(self, link: Words) -> bool | None:
        return self.live.orientation(link) if self.prior else self.recent.chart.orientation(link)

    def pick(self, prompts: tuple[Words, ...], link: Words) -> int:
        if not self.available or not 1 <= len(prompts) <= 16 or not link:
            raise ValueError("unavailable trial")
        if self.mode == "first":
            return 0
        if self.mode in ("strict", "split"):
            values = [value(self.recent.chart, p, link) for p in prompts]
            return max(range(len(prompts)), key=values.__getitem__)
        actor = self.live if self.prior else Successor(state=self.recent.chart)
        return choose(actor, prompts, link).position

    def observe(self, lesson: Lesson | None) -> Inquiry:
        if self.prior:
            return replace(self, live=self.live.observe(lesson))
        return replace(self, recent=self.recent.observe(lesson, strict=self.mode == "strict"))
