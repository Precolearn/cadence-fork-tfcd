"""Evidence from contiguous five-second examples, without a second persistent model."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .field import BATCH
from .pulse import I16, PARTS, SIZE, Memory

I64 = NDArray[np.int64]
DIM = 2 * SIZE
LOW = PARTS**2 * SIZE * 16**2
HIGH = PARTS**2 * SIZE * 64**2
RECENT = 40
REASONS = {
    "warming": "還沒有收滿五秒連續資料。",
    "silent": "這一秒沒有足夠證據認出名稱。",
    "different": "最近五秒最像的名稱和這一秒不同。",
    "ambiguous": "最近五秒同時接近不同名稱，無法分辨。",
    "distant": "這段離過去的同名示範太遠。",
    "supported": "最近五秒和這一秒指向同名示範，距離也在範圍內。",
}


def profile(codes: I16) -> I64:
    if (
        codes.shape != (PARTS, SIZE)
        or codes.dtype != np.int16
        or codes.min() < -1280
        or codes.max() > 1280
    ):
        raise ValueError("invalid five-second codes")
    x = codes.astype(np.int64)
    s = x.sum(axis=0)
    spread = (np.abs(PARTS * x - s).sum(axis=0) + PARTS // 2) // PARTS
    return np.concatenate((s, spread))


def partial_profile(codes: I16) -> I64:
    """Scale complete seconds to the units of a five-second summary without adding frames."""
    if (
        codes.ndim != 2
        or not 2 <= len(codes) < PARTS
        or codes.shape[1] != SIZE
        or codes.dtype != np.int16
        or codes.min() < -1280
        or codes.max() > 1280
    ):
        raise ValueError("expected two to four complete one-second codes")
    n = len(codes)
    x = codes.astype(np.int64)
    s = x.sum(axis=0)
    deviations = np.abs(n * x - s).sum(axis=0)
    return np.concatenate(
        ((2 * PARTS * s + n) // (2 * n), (2 * PARTS * deviations + n * n) // (2 * n * n))
    )


def distances(left: I64, right: I64) -> I64:
    for v in (left, right):
        if (
            v.ndim != 2
            or v.shape[1] != DIM
            or v.dtype != np.int64
            or not np.all((v >= -6400) & (v <= 6400))
        ):
            raise ValueError("invalid profile matrix")
    # The largest valid squared distance can exceed 32-bit signed arithmetic.
    norms = np.sum(left * left, axis=1)[:, None] + np.sum(right * right, axis=1)
    return np.asarray(norms - 2 * (left @ right.T), dtype=np.int64)


@dataclass(frozen=True)
class Familiarity:
    reason: str
    frames: int
    matched: str | None = None
    nearest: int | None = None
    other: int | None = None
    radius2: int | None = None

    def message(self, primary: str | None, strength: int) -> dict[str, Any]:
        return dict(
            reason=self.reason,
            seconds=self.frames,
            primary=primary,
            raw_strength=strength,
            matched=self.matched,
            nearest2=self.nearest,
            other2=self.other,
            radius2=self.radius2,
        )


class Profiles:
    def __init__(self, memory: Memory):
        known: list[I64] = []
        names = []
        radii = []
        for word, table in memory.clips.items():
            rows = np.stack([profile(v) for v in table.reshape(-1, PARTS, SIZE)])
            if len(rows) == 1:
                m = rows[0, SIZE:]
                radii.append(min(HIGH, LOW + 4 * int(m @ m)))
            else:
                q = distances(rows, rows)
                np.fill_diagonal(q, HIGH)
                radii.extend(np.clip(2 * q.min(axis=1), LOW, HIGH).tolist())
            names.extend([word] * len(rows))
            known.extend(rows)
        self.words = tuple(names)
        self.bank = np.stack(known) if known else np.empty((0, DIM), dtype=np.int64)
        self.bank.flags.writeable = False
        self.radii = tuple(radii)
        self.foreign = {k: np.array([w != k for w in names]) for k in dict.fromkeys(names)}
        self.last: deque[I16] = deque(maxlen=PARTS)

    def reset(self) -> None:
        self.last.clear()

    def match(self, row: I64, primary: str | None) -> Familiarity:
        if primary is None:
            return Familiarity("silent", PARTS)
        if primary not in self.foreign:
            raise ValueError("unknown primary label")
        values = distances(row[None], self.bank)[0]
        position = int(values.argmin())
        closest = self.words[position]
        second = values[self.foreign[closest]]
        other = int(second.min()) if len(second) else None
        d = int(values[position])
        r = self.radii[position]
        if other is not None and (other <= d or 5 * d > 3 * other):
            reason = "ambiguous"
        elif closest != primary:
            reason = "different"
        elif d > r:
            reason = "distant"
        else:
            reason = "supported"
        return Familiarity(reason, PARTS, closest, d, other, r)

    def push(self, code: I16, primary: str | None, *, short: bool = False) -> Familiarity:
        if code.shape != (SIZE,) or code.dtype != np.int16 or code.min() < -1280 or code.max() > 1280:
            raise ValueError("invalid observation")
        self.last.append(code.copy())
        if len(self.last) < PARTS:
            if short and len(self.last) >= 2:
                result = self.match(partial_profile(np.stack(tuple(self.last))), primary)
                return replace(result, frames=len(self.last))
            return Familiarity("warming", len(self.last))
        return self.match(profile(np.stack(tuple(self.last))), primary)


class Discovery:
    """Ask about one of the ten present examples. Remember only bounded, unnamed profiles."""

    def __init__(self) -> None:
        self.recent: deque[I64] = deque(maxlen=RECENT)

    def choose(self, profiles: Profiles, candidates: I64) -> tuple[int, list[int]]:
        if candidates.shape != (BATCH, DIM):
            raise ValueError("ten completed examples required")
        references = np.vstack((*self.recent, candidates)) if self.recent else candidates
        now = distances(references, candidates)
        remaining = np.full(len(references), HIGH, dtype=np.int64)
        if len(profiles.words):
            remaining = np.minimum(remaining, distances(references, profiles.bank).min(axis=1))
        gains = np.maximum(0, remaining[:, None] - now).sum(axis=0)
        self.recent.extend(v.copy() for v in candidates)
        return int(gains.argmax()), gains.tolist()
