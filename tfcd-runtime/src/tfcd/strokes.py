"""One-stroke signs learned locally. The caller must supply a grounded vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .certificates import Array

POINTS = 32
SCALE = 128
SLOTS = 4
WORDS = 16
SPLIT = 0.28
UNKNOWN = 0.43
AMBIGUOUS = 0.08
OUTLIER = 0.55
LIMIT = 4096


def normalize(line: object) -> Array:
    """Discard absolute location, scale, dwell time and pen speed. Preserve order."""
    if (
        not isinstance(line, list)
        or not 2 <= len(line) <= 256
        or any(
            not isinstance(p, list)
            or len(p) != 2
            or any(type(v) is not int or not 0 <= v <= LIMIT for v in p)
            for p in line
        )
    ):
        raise ValueError("expected bounded integer points")
    xy = np.asarray(line, dtype=np.float64)
    distance = np.hypot(*np.diff(xy, axis=0).T)
    arc = np.r_[0.0, np.cumsum(distance)]
    if arc[-1] < 8:
        raise ValueError("stroke too short")
    mask = np.r_[True, distance > 0]
    t = np.linspace(0.0, arc[-1], POINTS)
    sampled = np.column_stack([np.interp(t, arc[mask], v[mask]) for v in xy.T])
    centered = sampled - sampled.mean(axis=0)
    radius = float(np.sqrt(np.sum(centered**2) / POINTS))
    if radius < 1.0:
        raise ValueError("degenerate stroke")
    return np.asarray(np.rint(centered * (SCALE / radius)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Match:
    nearest: str
    distance: float
    gap: float | None

    @property
    def word(self) -> str | None:
        if self.distance > UNKNOWN or (self.gap is not None and self.gap < AMBIGUOUS):
            return None
        return self.nearest


@dataclass(slots=True)
class Center:
    count: int
    shape: Array


def _distances(points: Array, bank: Array) -> Array:
    return np.asarray(
        np.sqrt(np.sum((points - bank) ** 2, axis=(1, 2)) / POINTS) / SCALE, dtype=np.float64
    )


class StrokeBook:
    """Bounded online supervised clustering. Reading a stroke never trains on a guess."""

    def __init__(self) -> None:
        self.entries: dict[str, list[Center]] = {}
        self._bank: Array | None = None
        self._names: list[str] = []

    def teach(self, word: str, line: object, allowed: set[str]) -> str:
        if not isinstance(word, str) or word not in allowed or not 1 <= len(word) <= 16:
            raise ValueError("ungrounded sign")
        sample = normalize(line)
        if word not in self.entries and len(self.entries) >= WORDS:
            return "full"
        group = self.entries.setdefault(word, [])
        self._bank = None
        if group:
            distance = _distances(sample, np.stack([c.shape for c in group]))
            closest = int(distance.argmin())
            d = float(distance[closest])
            if d <= SPLIT or len(group) == SLOTS:
                if d > OUTLIER:
                    return "outlier"
                c = group[closest]
                c.count = min(65535, c.count + 1)
                c.shape = np.rint(c.shape + (sample - c.shape) / min(32, c.count))
                return "updated"
        group.append(Center(1, sample))
        return "created"

    def match(self, line: object) -> Match | None:
        sample = normalize(line)
        if not self.entries:
            return None
        if self._bank is None:
            rows = [(w, c.shape) for w in sorted(self.entries) for c in self.entries[w]]
            self._names = [word for word, _ in rows]
            self._bank = np.stack([p for _, p in rows])
        distances = _distances(sample, self._bank)
        order = np.argsort(distances, kind="stable")
        word = self._names[order[0]]
        distance = float(distances[order[0]])
        other = next((float(distances[i]) for i in order[1:] if self._names[i] != word), None)
        return Match(word, distance, None if other is None else other - distance)

    def pack(self) -> dict[str, Any]:
        return {
            word: [[p.count, p.shape.astype(int).ravel().tolist()] for p in group]
            for word, group in self.entries.items()
        }

    @classmethod
    def read(cls, data: dict[str, Any], allowed: set[str]) -> StrokeBook:
        if not isinstance(data, dict) or not 1 <= len(data) <= WORDS:
            raise ValueError("word limit")
        result = cls()
        for word, group in data.items():
            if word not in allowed or not 1 <= len(group) <= SLOTS:
                raise ValueError("invalid sign")
            result.entries[word] = []
            for n, coords in group:
                if (
                    type(n) is not int
                    or not 1 <= n <= 65535
                    or len(coords) != POINTS * 2
                    or any(type(v) is not int or abs(v) > 725 for v in coords)
                ):
                    raise ValueError("invalid prototype")
                shape = np.asarray(coords, dtype=np.float64).reshape(POINTS, 2)
                result.entries[word].append(Center(n, shape))
        return result
