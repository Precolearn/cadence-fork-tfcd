"""Bounded S2 sufficient statistics and explicit, revocable residual assumptions."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

from .certificates import Array


@dataclass(slots=True)
class ResidualWindow:
    """Recheck a frozen reference on a continuous stream. Revocation is latched."""

    sigma: float
    history: list[float] = field(default_factory=list, init=False)
    revoked: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("positive reference scale required")

    def observe(self, residual: float) -> bool:
        if not math.isfinite(residual):
            raise ValueError("nonfinite residual")
        if not self.revoked:
            self.history.append(max(-5.0, min(5.0, residual / self.sigma)))
            if len(self.history) > 16:
                self.history.pop(0)
            if len(self.history) == 16 and abs(math.fsum(self.history)) >= 16 * 1.95:
                self.revoked = True
        return self.revoked


class Archive:
    """Confirmed class/transition keys only. Preserve one quantized boundary cue per class."""

    def __init__(self, classes: int, width: int):
        if (
            type(classes) is not int
            or type(width) is not int
            or not (1 <= classes <= 256 and 1 <= width <= 256)
        ):
            raise ValueError("archive dimensions")
        self.width = width
        self.data = np.zeros(
            classes,
            dtype=[("count", "<u8"), ("mean", "<f4", width), ("edge", "i1", width), ("min", "<f4")],
        )

    @property
    def nbytes(self) -> int:
        return self.data.nbytes

    def _unit(self, x: Array) -> Array:
        if x.shape != (self.width,) or not np.isfinite(x).all():
            raise ValueError("invalid cue")
        norm = float(np.linalg.norm(x))
        if not 1e-12 <= norm < 1e100:
            raise ValueError("cue norm")
        return x / norm

    def insert(self, slot: int, x: Array) -> None:
        if type(slot) is not int or not 0 <= slot < len(self.data):
            raise ValueError("unknown class")
        row = self.data[slot]
        n = int(row["count"])
        if n >= 2**53:
            raise OverflowError("retire this archive")
        key = self._unit(x)
        mean = row["mean"]
        sim = float(key @ mean) / max(float(np.linalg.norm(mean)), 1e-12)
        if n == 0 or sim < float(row["min"]):
            row["edge"] = np.rint(127 * key).astype("i1")
            row["min"] = 1.0 if n == 0 else max(-1.0, min(1.0, sim))
        mean += (key - mean) / (n + 1)
        row["count"] = n + 1

    def choose(self, x: Array) -> int:
        key = self._unit(x)
        used = np.flatnonzero(self.data["count"])
        if not len(used):
            raise ValueError("no confirmed class")
        means = self.data["mean"][used].astype(np.float64)
        norms = np.linalg.norm(means, axis=1)
        if not np.any(norms > 1e-12):
            raise ValueError("ambiguous classes")
        sim = (means @ key) / np.maximum(norms, 1e-12)
        sim[norms <= 1e-12] = -np.inf
        return int(used[np.argmax(sim)])

    def pack(self) -> bytes:
        return struct.pack("<HH", len(self.data), self.width) + self.data.tobytes()

    @classmethod
    def unpack(cls, payload: bytes) -> Archive:
        if len(payload) < 4:
            raise ValueError("missing archive")
        result = cls(*struct.unpack_from("<HH", payload))
        if len(payload) != result.nbytes + 4:
            raise ValueError("invalid archive length")
        data = result.data
        data[:] = np.frombuffer(payload[4:], dtype=data.dtype)
        if not (
            np.all(np.linalg.norm(data["mean"], axis=1) < 1.001)
            and np.all(abs(data["min"]) <= 1.0)
            and np.all(data["count"] <= 2**53)
        ):
            raise ValueError("invalid archive data")
        return result
