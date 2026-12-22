"""Infer a signed permutation between image motion and experienced effects.

This is a finite model of axis-aligned gestures, not a general visual recognizer.
Store only dated word/direction pairs. Never store pixels or a camera identifier.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from typing import Any

from .induction import Move, delta

WIDTH = 160
HEIGHT = 90
CAP = 12
SOURCES = ("desk", "camera")
AXES = (1, 2, -1, -2)
Map = tuple[int, int]
D4: tuple[Map, ...] = tuple((u, v) for u in AXES for v in AXES if abs(u) != abs(v))


def project(view: Map, effect: int) -> int:
    return view[abs(effect) - 1] * (1 if effect > 0 else -1)


def unproject(view: Map, sensor: int) -> int:
    return next(t for t in AXES if project(view, t) == sensor)


def names(words: dict[str, Move]) -> dict[int, str]:
    """Select a short alias for a meaning the agent has independently learned."""
    out = {}
    for t in AXES:
        synonyms = [w for w, d in words.items() if d == delta(t)]
        if synonyms:
            out[t] = min(synonyms, key=lambda w: (len(w), w))
    return out


@dataclass(frozen=True, slots=True)
class Pair:
    tick: int
    word: str
    effect: int
    observed: int

    def agrees(self, view: Map) -> bool:
        return project(view, self.effect) == self.observed


@dataclass(frozen=True, slots=True)
class Alignment:
    recent: tuple[Pair, ...]
    possible: tuple[Map, ...]

    @property
    def live(self) -> Map | None:
        if len(self.possible) != 1:
            return None
        best = self.possible[0]
        count = Counter(abs(r.effect) for r in self.recent if r.agrees(best))
        # A single contradiction immediately suspends use until at least a new
        # corroboration. Require independent observations on each axis.
        if count[1] < 2 or count[2] < 2 or not self.recent[-1].agrees(best):
            return None
        return best

    def request(self, words: dict[int, str]) -> int | None:
        if not words:
            return None

        def priority(t: int) -> tuple[int, int, int, int, int]:
            projections = {project(h, t) for h in self.possible}
            conflicts = sum(
                abs(r.effect) == abs(t)
                and r.observed not in {project(h, r.effect) for h in self.possible}
                for r in self.recent[-1:]
            )
            return (
                -conflicts,
                -len(projections),
                sum(abs(r.effect) == abs(t) for r in self.recent),
                sum(r.effect == t for r in self.recent),
                AXES.index(t),
            )

        return min(words, key=priority)


@dataclass(frozen=True, slots=True)
class Viewpoint:
    history: tuple[Pair, ...] = ()
    since: int = 0

    def add(self, pair: Pair) -> Viewpoint:
        if (
            pair.effect not in AXES
            or pair.observed not in AXES
            or not pair.word
            or (self.history and self.history[-1].tick >= pair.tick)
        ):
            raise ValueError("invalid view correspondence")
        kept = (*self.history[-(CAP - 1) :], pair)
        # Another calibration after confirmation starts a new inspection. Even
        # an unchanged first axis says nothing about the other axis.
        since = pair.tick if self.fit().live is not None else max(self.since, kept[0].tick)
        return Viewpoint(kept, since)

    def fit(self) -> Alignment:
        """Keep the longest recent suffix reproducible with at most one bad pair."""
        current = tuple(p for p in self.history if p.tick >= self.since)
        for i in range(len(current) + 1):
            recent = current[i:]
            possible = tuple(h for h in D4 if sum(not r.agrees(h) for r in recent) <= 1)
            if possible:
                return Alignment(recent, possible)
        raise AssertionError("empty history admits every map")

    def pack(self) -> list[Any]:
        return [self.since, [[e.tick, e.word, e.effect, e.observed] for e in self.history]]

    @classmethod
    def read(cls, data: object, clock: int, words: dict[str, Move]) -> Viewpoint:
        if not isinstance(data, list) or len(data) != 2 or type(data[0]) is not int:
            raise ValueError("invalid view epoch")
        since, records = data
        if not isinstance(records, list) or not 1 <= len(records) <= CAP:
            raise ValueError("invalid view history")
        history = []
        previous = 0
        for row in records:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("invalid alignment row")
            t, w, e, d = row
            if (
                type(t) is not int
                or not previous < t <= clock
                or not isinstance(w, str)
                or type(e) is not int
                or type(d) is not int
                or d not in AXES
                or words.get(w) != delta(e)
            ):
                raise ValueError("unverified label or time")
            previous = t
            history.append(Pair(t, w, e, d))
        if since not in {r.tick for r in history}:
            raise ValueError("missing beginning of inspection")
        return cls(tuple(history), since)


@dataclass(frozen=True, slots=True)
class Motion:
    directions: tuple[int, ...]
    reason: str
    extent: int = 0


def _corners(points: list[Move], tolerance: float) -> list[Move]:
    """Ramer-Douglas-Peucker with a segment distance, including a return to origin."""
    first, last = points[0], points[-1]
    u, v = last[0] - first[0], last[1] - first[1]
    norm = u * u + v * v
    far = 0
    error = tolerance**2
    peak = 0.0
    peak_at = 0
    for i, (x, y) in enumerate(points[1:-1], 1):
        dx = x - first[0]
        dy = y - first[1]
        factor = min(1.0, max(0.0, (dx * u + dy * v) / norm)) if norm else 0.0
        # Even with zero perpendicular error, a return along the same line
        # changes the experienced sequence. Preserve such reversals.
        if factor > peak:
            peak, peak_at = factor, i
        backtrack = norm * (peak - factor) ** 2
        if backtrack > error:
            far, error = peak_at, backtrack
        d = (dx - factor * u) ** 2 + (dy - factor * v) ** 2
        if d > error:
            far = i
            error = d
    if not far:
        return [first, last]
    return _corners(points[: far + 1], tolerance)[:-1] + _corners(points[far:], tolerance)


def motion(line: object) -> Motion:
    if not isinstance(line, list) or not 3 <= len(line) <= 200:
        raise ValueError("expected 3 to 200 viewport samples")
    points = []
    lost = False
    for pair in line:
        if pair is None:
            lost = True
        elif (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or not (0 <= pair[0] < WIDTH and 0 <= pair[1] < HEIGHT)
        ):
            raise ValueError("invalid viewport sample")
        else:
            points.append((pair[0], pair[1]))
    if lost:
        return Motion((), "有影格失去目標，請縮短距離或避開遮擋再試。")
    if any(math.dist(a, b) > 14 for a, b in pairwise(points)):
        return Motion((), "位置突然跳動，請放慢示範。")
    smooth: list[Move] = [points[0]]
    for i in range(1, len(points) - 1):
        piece = points[i - 1 : i + 2]
        smooth.append((int(median(v[0] for v in piece)), int(median(v[1] for v in piece))))
    smooth.append(points[-1])
    extent = max(max(v[j] for v in smooth) - min(v[j] for v in smooth) for j in (0, 1))
    if extent < 10:
        return Motion((), "移動太短，請把標記移遠一些。", extent)
    pivots = _corners(smooth, max(2.5, min(5.0, 0.08 * extent)))
    if len(pivots) > 5:
        return Motion((), "轉折過多，先試一到四段直線。", extent)
    result: list[int] = []
    simplified = 0.0
    for p, q in pairwise(pivots):
        a, b = q[0] - p[0], q[1] - p[1]
        near, far = sorted((abs(a), abs(b)))
        if far < 8 or near > max(2, 0.24 * far):
            return Motion((), "方向不明確，請水平或垂直移動。", extent)
        simplified += math.hypot(a, b)
        d = (1 if a > 0 else -1) if abs(a) > abs(b) else (2 if b > 0 else -2)
        if not result or result[-1] != d:
            result.append(d)
    length = sum(math.dist(a, b) for a, b in pairwise(smooth))
    if simplified < 0.60 * length:
        return Motion((), "晃動幅度過大，請穩住標記再試。", extent)
    return Motion(tuple(result), "", extent)
