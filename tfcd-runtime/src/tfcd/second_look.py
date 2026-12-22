"""Read a second modality only on ambiguous recall. Both maps use one immutable native snapshot."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .activity import features
from .associations import HEADER, Associations, FrozenRecall, Recall
from .certificates import Array
from .journal import MAX_PAYLOAD
from .session import AuditSession

PAIR = struct.Struct("<4sII")


def angular(window: Array) -> Array:
    """Numerical scaling, not a conversion to acceleration. Three gyroscopes, 125 samples each."""
    data = np.asarray(window, dtype=np.float64)
    if data.shape != (3, 125, 3) or not (np.abs(data) <= 64).all():
        raise ValueError("invalid triaxial rotation")
    return np.stack([features(np.pad(site / 4.0, ((0, 3), (0, 0)), mode="edge")) for site in data])


def _split(doc: bytes) -> tuple[bytes, bytes]:
    n = HEADER.unpack_from(doc, 32)[-1]
    a = 32 + HEADER.size
    return doc[a : a + n], doc[32:a] + doc[a + n :]


def _reassemble(part: bytes, controller: bytes) -> bytes:
    raw = part[: HEADER.size] + controller + part[HEADER.size :]
    return hashlib.sha256(raw).digest() + raw


def combined(agent: AuditSession, primary: Associations, other: Associations) -> bytes:
    if primary is other or not primary.merge or not other.merge:
        raise ValueError("two separately learned maps required")
    native, p = _split(primary.checkpoint(agent))
    copy, q = _split(other.checkpoint(agent))
    if native != copy:
        raise ValueError("different tasks")
    raw = PAIR.pack(b"AL01", len(native), len(p)) + native + p + q
    if len(raw) + 32 > MAX_PAYLOAD:
        raise ValueError("recall budget")
    return hashlib.sha256(raw).digest() + raw


def _clear(row: Recall) -> int | None:
    return (
        row.combined if row.combined is not None and all(v == row.combined for v in row.votes) else None
    )


@dataclass(frozen=True, slots=True)
class Decision:
    action: int | None
    asked: bool
    available: bool


class SecondLook:
    def __init__(self, model: Array, data: bytes):
        if (
            not 32 + PAIR.size < len(data) <= MAX_PAYLOAD
            or hashlib.sha256(data[32:]).digest() != data[:32]
        ):
            raise ValueError("corrupt paired memory")
        tag, n, p = PAIR.unpack_from(data, 32)
        a = 32 + PAIR.size
        b = a + n
        if tag != b"AL01" or p < HEADER.size or b + p + HEADER.size > len(data):
            raise ValueError("bad header or missing modality")
        native = data[a:b]
        first = FrozenRecall(model, _reassemble(data[b : b + p], native))
        second = FrozenRecall(model, _reassemble(data[b + p :], native))
        self._agent = first._agent
        self._maps = (first._bank, second._bank)
        if self.checkpoint() != data:
            raise ValueError("record not canonical")

    def checkpoint(self) -> bytes:
        return combined(self._agent, *self._maps)

    @property
    def conflicts(self) -> tuple[bool, bool]:
        return (self._maps[0].conflicted, self._maps[1].conflicted)

    def strict(self, reading: Array, observation: Array, *, rotation: bool = False) -> int | None:
        selected = self._maps[int(rotation)]
        hints = selected.cues(observation)
        if selected.conflicted:
            return None
        active = selected.active
        votes = {i: self._agent.recall(reading, i) for i in range(8) if active & (1 << i)}
        return _clear(selected._resolve(hints, votes))

    def query(self, reading: Array, body: Array, extra: Callable[[], Array | None]) -> Decision:
        primary = self.strict(reading, body)
        if primary is not None:
            return Decision(primary, False, False)
        more = extra()
        if more is None:
            return Decision(None, True, False)
        return Decision(self.strict(reading, more, rotation=True), True, True)

    def responses(self, readings: Array) -> tuple[tuple[int, ...], ...]:
        """Distinct policies linked to retained positive outcomes, with no context ID."""
        data = np.asarray(readings, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 4 or not 1 <= len(data) <= 8 or not np.isfinite(data).all():
            raise ValueError("need one to eight finite stimuli")
        mask = self._maps[0].active | self._maps[1].active
        return tuple(
            sorted({tuple(self._agent.recall(x, i) for x in data) for i in range(8) if mask & (1 << i)})
        )
