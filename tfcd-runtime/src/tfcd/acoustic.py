"""A small isolated-sound memory. There is no speech recognizer or hidden language service."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from .certificates import Array

RATE: Final = 8000
FRAMES: Final = 24
BANDS: Final = 24
DIM: Final = 20
GAIN: Final = 7
TEMPLATE: Final = FRAMES * DIM
MAX_WORDS: Final = 12
SLOTS: Final = 8
OTHER: Final = "∅"  # Reserved outside both executable alphabets.
PAD: Final = 4
DEN: Final = 2 * FRAMES * DIM * GAIN * GAIN
Ints = NDArray[np.int32]


def _bank() -> tuple[Array, Array]:
    mel = (700 + 70) * np.exp(np.linspace(0, math.log((700 + 3850) / (700 + 70)), BANDS + 2)) - 700
    frequencies = np.fft.rfftfreq(256, 1 / RATE)[:, None]
    left = (frequencies - mel[:-2]) / (mel[1:-1] - mel[:-2])
    right = (mel[2:] - frequencies) / (mel[2:] - mel[1:-1])
    filters = np.maximum(0, np.minimum(left, right))
    dct = np.cos(np.pi / BANDS * (np.arange(BANDS)[:, None] + 0.5) * np.arange(1, 13)) * math.sqrt(
        2 / BANDS
    )
    return filters / filters.sum(axis=0), dct


FILTERS, DCT = _bank()
TAPER = np.hanning(200)


def encode(samples: Array) -> bytes:
    """8 kHz linear PCM, already isolated by the caller. Discard quiet ends, not word boundaries."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not 640 <= len(x) <= 24000 or not np.all(np.abs(x) <= 1.0):
        raise ValueError("need an isolated sound of 0.08 to 3 seconds in [-1,1]")
    x = x - x.mean()
    x = np.pad(x, (100, 100))
    frames = np.lib.stride_tricks.sliding_window_view(x, 200)[::80]
    energy = np.mean(frames**2, axis=1)
    peak = float(np.max(energy))
    if peak < 1e-6:
        raise ValueError("sound too quiet")
    active = np.flatnonzero(energy > peak * 0.0005)
    if len(active) < 5:
        raise ValueError("insufficient active frames")
    start, end = max(0, int(active[0]) - 1), int(active[-1]) + 2
    v = np.concatenate((x[:1], x[1:] - 0.96 * x[:-1]))
    windows = np.lib.stride_tricks.sliding_window_view(v, 200)[::80][start:end]
    power = np.abs(np.fft.rfft(windows * TAPER, n=256)) ** 2
    spectrum = power @ FILTERS
    cepstrum = np.log(np.maximum(spectrum, spectrum.max() * 1e-7)) @ DCT
    cepstrum -= 0.45 * cepstrum.mean(axis=0)
    level = np.log(np.maximum(energy[start:end] / peak, 1e-5))
    if len(cepstrum) < 2:
        raise ValueError("sound too brief")
    smooth = np.pad(np.column_stack((cepstrum, level)), ((1, 1), (0, 0)), mode="edge")
    smooth = (smooth[:-2] + 2 * smooth[1:-1] + smooth[2:]) * 0.25
    t = np.linspace(0, len(smooth) - 1, FRAMES)
    out = np.stack([np.interp(t, np.arange(len(col)), col) for col in smooth.T], axis=1)
    padded = np.pad(out, ((1, 1), (0, 0)), mode="edge")
    delta = 0.6 * (padded[2:] - padded[:-2])
    value = np.column_stack((out[:, :12], delta[:, :6], out[:, 12], delta[:, 12]))
    return np.asarray(np.clip(np.rint(value * GAIN), -127, 127), dtype=np.int8).tobytes()


def unpack(clip: bytes) -> Array:
    if not isinstance(clip, bytes) or len(clip) != TEMPLATE or 128 in clip:
        raise ValueError("invalid acoustic template")
    return np.frombuffer(clip, dtype="i1").reshape(FRAMES, DIM).astype(np.float64)


def _cost(a: Array, b: Array, warp: bool) -> Ints:
    """Banded dynamic time warping. Every complete alignment has total weight 2*FRAMES."""
    u = a.reshape(-1, DIM)
    v = b.reshape(-1, DIM)
    d = np.einsum("ij,ij->i", u, u)[:, None] + np.einsum("ij,ij->i", v, v) - 2 * (u @ v.T)
    cost = d.astype(np.int32).reshape(len(a), FRAMES, len(b), FRAMES).transpose(1, 3, 0, 2)
    if not warp:
        ids = np.arange(FRAMES)
        return np.asarray(2 * cost[ids, ids].sum(axis=0), dtype=np.int32)
    high = np.full((len(a), len(b)), 1000000000, dtype=np.int32)
    previous = [np.zeros_like(high), *([high] * FRAMES)]
    for i in range(FRAMES):
        row = [high] * (FRAMES + 1)
        for j in range(max(0, i - PAD), min(FRAMES, i + PAD + 1)):
            step = cost[i, j]
            side = np.minimum(previous[j + 1], row[j]) + 100
            row[j + 1] = np.minimum(previous[j] + step, side) + step
        previous = row
    return previous[FRAMES]


def distances(queries: tuple[bytes, ...], bank: tuple[bytes, ...], *, warp: bool = True) -> Ints:
    if not (1 <= len(queries) <= 4096 and 1 <= len(bank) <= MAX_WORDS * SLOTS):
        raise ValueError("invalid acoustic batch")
    b = np.stack([unpack(x) for x in bank])
    return np.vstack(
        [
            _cost(np.stack([unpack(x) for x in queries[start : start + 24]]), b, warp)
            for start in range(0, len(queries), 24)
        ]
    )


@dataclass(frozen=True, slots=True)
class Guess:
    first: str | None
    cost: int
    rival: int | None
    limit: int

    @property
    def word(self) -> str | None:
        separated = self.rival is None or self.cost * 5 <= self.rival * 4
        return self.first if self.first != OTHER and separated and self.cost <= self.limit else None

    def details(self) -> dict[str, Any]:
        return dict(
            word=self.word,
            first=self.first,
            distance=self.cost / DEN,
            limit=self.limit / DEN,
            rival=self.rival / DEN if self.rival is not None else None,
        )


@dataclass(frozen=True)
class Sounds:
    items: tuple[tuple[str, bytes], ...] = ()

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(sorted({w for w, _ in self.items}))

    @property
    def bank(self) -> tuple[bytes, ...]:
        return tuple(z for _, z in self.items)

    def teach(self, label: str, clip: bytes, allowed: set[str]) -> Sounds:
        if not isinstance(label, str) or not 1 <= len(label) <= 16 or label not in allowed:
            raise ValueError("not a known word")
        unpack(clip)
        if (label, clip) in self.items:
            return self
        ids = [j for j, (a, _) in enumerate(self.items) if a == label]
        if not ids and len(self.words) >= MAX_WORDS:
            raise ValueError("acoustic word limit")
        retained = list(self.items)
        if len(ids) >= SLOTS:
            values = tuple(self.items[j][1] for j in ids)
            matrix = distances(values, values)
            np.fill_diagonal(matrix, 1000000000)
            # Keep the new correction and retire one of the two most similar old examples.
            del retained[ids[int(np.argmin(matrix)) // len(ids)]]
        return Sounds((*retained, (label, clip)))

    @cached_property
    def limit(self) -> int:
        if not self.bank:
            return 0
        d = distances(self.bank, self.bank)
        nearest = []
        for i, (w, _) in enumerate(self.items):
            same = [int(d[i, j]) for j, (v, _) in enumerate(self.items) if v == w and i != j]
            if same:
                nearest.append(min(same))
        if not nearest:
            return 2 * DEN
        raw = sorted(nearest)[(9 * len(nearest) - 1) // 10]
        return max(DEN // 2, raw * 3 // 2)

    def classify(self, queries: tuple[bytes, ...], *, warp: bool = True) -> list[Guess]:
        if not self.items:
            raise ValueError("no sound demonstrations")
        dist = distances(queries, self.bank, warp=warp)
        names = self.words
        scores = np.stack(
            [dist[:, [i for i, (a, _) in enumerate(self.items) if a == w]].min(axis=1) for w in names],
            axis=1,
        )
        out = []
        for row in scores:
            best = int(row.argmin())
            cost = int(row[best])
            rival = int(np.partition(row, 1)[1]) if len(row) > 1 else None
            word = names[best] if cost != rival else None
            out.append(Guess(word, cost, rival, self.limit))
        return out

    def pack(self) -> list[list[str]]:
        return [[label, base64.b64encode(code).decode("ascii")] for label, code in self.items]

    @classmethod
    def read(cls, raw: object, allowed: set[str]) -> Sounds:
        if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_WORDS * SLOTS:
            raise ValueError("acoustic archive size")
        book = cls()
        for row in raw:
            if not isinstance(row, list) or len(row) != 2 or not all(isinstance(v, str) for v in row):
                raise ValueError("invalid acoustic archive")
            book = book.teach(row[0], base64.b64decode(row[1], validate=True), allowed | {OTHER})
        if book.pack() != raw:
            raise ValueError("noncanonical acoustic archive")
        return book
