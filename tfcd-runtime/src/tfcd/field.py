"""Learn a growing set of sensor names with one request per observation block."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .activity import WIDTH
from .certificates import Array
from .grounding import SENSORS
from .journal import MAX_PAYLOAD

CHANNELS = tuple(SENSORS)
BATCH = 10
CAP = 24
PER_WORD = 8
DIM = 47
RADIUS = 0.42
MAX_DISTANCE = 0.5
MIN_GAP = 0.04
MAGIC = b"TCFLD001"


def read_frame(
    sample: dict[str, Any], channels: tuple[str, ...], previous: int
) -> tuple[int, list[list[float]], bool]:
    if not isinstance(sample, dict) or set(sample) != {"at_ns", *channels}:
        raise ValueError("one time and one triple per configured sensor required")
    ns = sample["at_ns"]
    if type(ns) is not int or not previous < ns < 2**63:
        raise ValueError("monotonic nonnegative nanoseconds required")
    vectors = [sample[k] for k in channels]
    if any(
        not isinstance(v, list)
        or len(v) != 3
        or any(type(a) not in (float, int) or not -156 <= a <= 156 for a in v)
        for v in vectors
    ):
        raise ValueError("expected finite xyz in m/s2")
    gap = previous >= 0 and not 32000000 <= ns - previous <= 48000000
    return ns, vectors, gap


def agreement(torso: str | None, leg: str | None, arm: str | None = None) -> str | None:
    if torso == leg:
        return torso
    return arm if arm in (torso, leg) else None


def encode(x: Array) -> Array:
    """Keep mean orientation and log amplitudes. No fitted dictionary or subject ID."""
    a = np.asarray(x, dtype=np.float64)
    if (
        a.ndim < 1
        or a.shape[-1] != WIDTH
        or not np.all(np.abs(a) < 1e6)
        or not np.all(a[..., 0] == 1)
        or np.any(a[..., 17:21] < 0)
    ):
        raise ValueError("invalid accelerometer features")
    parts = (
        6 * a[..., 1:5],
        a[..., 9:13],
        0.7 * np.log(0.001 + a[..., 17:21]),
        0.7 * a[..., 45:77],
        0.8 * a[..., 77:80],
    )
    return np.asarray(np.clip(np.concatenate(parts, axis=-1), -10, 10).astype("<f4"), dtype=np.float64)


def word_ok(name: str) -> bool:
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,24}", name) is not None


def distance2(x: Array, y: Array) -> Array:
    # Squared RMS. No [query, prototype, channel] scratch allocation.
    lengths = (x * x).sum(axis=1)[:, None] + (y * y).sum(axis=1)
    return np.asarray(np.maximum(lengths - 2 * x @ y.T, 0.0) / DIM, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Candidate:
    index: int
    gain: float


@dataclass(frozen=True, slots=True)
class Guess:
    nearest: str | None
    distance: float | None
    gap: float | None

    @property
    def word(self) -> str | None:
        if (
            self.distance is None
            or self.distance > MAX_DISTANCE
            or (self.gap is not None and self.gap < MIN_GAP)
        ):
            return None
        return self.nearest


@dataclass(frozen=True, slots=True)
class Prototype:
    count: int
    vector: Array


class Lexicon:
    """Each label keeps its own budget. Other words cannot evict or move its exemplars."""

    def __init__(self, channels: tuple[str, ...] = CHANNELS):
        if channels not in (CHANNELS, CHANNELS[:1]):
            raise ValueError("supply torso or torso, arm and leg")
        self.channels = channels
        self.groups: dict[str, list[Prototype]] = {}
        self._rows: Array | None = None

    @property
    def lessons(self) -> int:
        return sum(item.count for g in self.groups.values() for item in g)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.groups)

    @property
    def slots(self) -> int:
        return sum(map(len, self.groups.values()))

    def _points(self, channel: str) -> Array:
        j = self.channels.index(channel)
        if self._rows is None:
            self._rows = np.stack([p.vector for g in self.groups.values() for p in g])
        return self._rows[:, j, :]

    @staticmethod
    def _valid(a: Array, shape: tuple[int, ...]) -> None:
        if a.shape != shape or not np.all(np.abs(a) <= 10):
            raise ValueError("invalid observation")

    def select(self, torso: Array) -> Candidate:
        """One external answer. Only this batch and earlier labeled torso examples are visible."""
        self._valid(torso, (BATCH, DIM))
        kernel = 2 * RADIUS**2
        before = np.zeros(BATCH)
        if self.groups:
            before = np.exp(-distance2(torso, self._points("torso")).min(axis=1) / kernel)
        similarities = np.exp(-distance2(torso, torso) / kernel)
        improvements = np.maximum(similarities - before[:, None], 0).sum(axis=0)
        i = int(improvements.argmax())
        return Candidate(i, float(improvements[i]))

    def teach(self, word: str, row: Array) -> str:
        self._valid(row, (len(self.channels), DIM))
        if not word_ok(word):
            raise ValueError("expected 1-24 letters, digits or Han characters")
        if word not in self.groups and len(self.groups) >= CAP:
            raise ValueError("name capacity reached")
        if self.lessons >= 2**32 - 1:
            raise OverflowError("lesson limit")
        group = list(self.groups.get(word, ()))
        group.append(Prototype(1, row.astype("<f4").astype(np.float64)))
        operation = "new" if len(group) == 1 else "expand"
        if len(group) > PER_WORD:
            # Preserve the same choice of torso exemplars even if auxiliary channels are mispaired.
            items = np.stack([p.vector[0] for p in group])
            d = distance2(items, items)
            d[np.tril_indices(len(d))] = np.inf
            left, right = divmod(int(d.argmin()), len(d))
            x, y = group[left], group[right]
            count = x.count + y.count
            center = (x.count * x.vector + y.count * y.vector) / count
            group[left] = Prototype(count, center.astype("<f4").astype(np.float64))
            del group[right]
            operation = "merge"
        self.groups[word] = group
        self._rows = None
        return operation

    def squared(self, channel: str, batch: Array) -> Array:
        if channel not in self.channels or not self.groups or not 1 <= len(batch) <= 2048:
            raise ValueError("no applicable exemplars or invalid batch size")
        self._valid(batch, (len(batch), DIM))
        d = distance2(batch, self._points(channel))
        offsets = np.cumsum([0] + [len(g) for g in self.groups.values()])[:-1]
        return np.asarray(np.minimum.reduceat(d, offsets, axis=1), dtype=np.float64)

    def rank(self, channel: str, batch: Array) -> tuple[NDArray[np.int64], Array, Array]:
        byword = self.squared(channel, batch)
        indices = np.asarray(byword.argmin(axis=1), dtype=np.int64)
        best = np.sqrt(byword[np.arange(len(batch)), indices])
        gap = np.full(len(batch), np.inf)
        if len(self.groups) > 1:
            second = np.partition(byword, 1, axis=1)[:, 1]
            gap = np.sqrt(second) - best
        return indices, best, gap

    def guess(self, channel: str, point: Array) -> Guess:
        self._valid(point, (DIM,))
        if channel not in self.channels:
            raise ValueError("unknown channel")
        if not self.groups:
            return Guess(None, None, None)
        index, d, gap = self.rank(channel, point[None, :])
        return Guess(self.names[index[0]], float(d[0]), float(gap[0]) if np.isfinite(gap[0]) else None)

    def pack(self) -> bytes:
        table = [[name, [p.count for p in g]] for name, g in self.groups.items()]
        header = json.dumps([self.channels, table], ensure_ascii=False, separators=(",", ":")).encode()
        rows = b"".join(p.vector.astype("<f4").tobytes() for g in self.groups.values() for p in g)
        body = MAGIC + struct.pack("<H", len(header)) + header + rows
        if len(body) + 32 > MAX_PAYLOAD:
            raise OverflowError("journal capacity")
        return body + hashlib.sha256(body).digest()

    @classmethod
    def restore(cls, data: bytes) -> Lexicon:
        if (
            not isinstance(data, bytes)
            or not 42 < len(data) <= MAX_PAYLOAD
            or data[:8] != MAGIC
            or hashlib.sha256(data[:-32]).digest() != data[-32:]
        ):
            raise ValueError("invalid field memory")
        end = 10 + struct.unpack_from("<H", data, 8)[0]
        if not 10 < end <= min(8192, len(data) - 32):
            raise ValueError("invalid field header")
        try:
            channels, table = json.loads(data[10:end])
            if not isinstance(channels, list) or not isinstance(table, list) or len(table) > CAP:
                raise ValueError("invalid layout")
            book = cls(tuple(channels))
            rows = np.frombuffer(data[end:-32], "<f4").reshape(-1, len(channels), DIM).astype(np.float64)
            book._valid(rows, rows.shape)
            i = 0
            for word, counts in table:
                if (
                    not word_ok(word)
                    or word in book.groups
                    or not isinstance(counts, list)
                    or not 1 <= len(counts) <= PER_WORD
                ):
                    raise ValueError("invalid vocabulary")
                group = []
                for n in counts:
                    if type(n) is not int or not 1 <= n <= 2**32 - 1 or i >= len(rows):
                        raise ValueError("invalid prototype")
                    group.append(Prototype(n, rows[i]))
                    i += 1
                book.groups[word] = group
            if i != len(rows) or book.lessons >= 2**32 or book.pack() != data:
                raise ValueError("inconsistent field record")
        except (TypeError, RecursionError, IndexError) as error:
            raise ValueError("invalid field payload") from error
        return book
