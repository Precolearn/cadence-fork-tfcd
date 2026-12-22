"""Bind confirmed body observations to the native actor's own context. Frozen queries need no ID."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np

from .certificates import Array
from .field import DIM, encode
from .journal import MAX_PAYLOAD
from .session import AuditSession, Choice

SLOTS = 64
SITES = 3
HEADER = struct.Struct("<4sBBBBQQI")
ENTRY = struct.Struct("<BQ")
VECTOR = SITES * DIM * 4
MAX_TICK = 2**48


def _ensure_feature(features: Array) -> Array:
    data = np.asarray(features, dtype=np.float64)
    if data.shape != (SITES, DIM) or not (np.abs(data) <= 10).all():
        raise ValueError("expected one encoded three-site cue")
    return np.asarray(data.astype("<f4"), dtype=np.float64)


def _members(mask: int) -> tuple[int, ...]:
    return tuple(i for i in range(8) if (mask >> i) & 1)


def _action(votes: dict[int, int], mask: int) -> int | None:
    answers = {votes[i] for i in _members(mask)}
    return next(iter(answers)) if len(answers) == 1 else None


@dataclass(frozen=True, slots=True)
class Recall:
    combined: int | None
    agreed: int | None
    without_cue: int | None
    votes: tuple[int | None, ...]


class Associations:
    """A 64 slot associative memory. Do not pass a task label or currently correct action."""

    def __init__(self, *, merge: bool = True):
        if type(merge) is not bool:
            raise ValueError("invalid memory type")
        self.merge = merge
        self._x = np.zeros((SLOTS, SITES, DIM), dtype="<f4")
        self._mask = np.zeros(SLOTS, dtype="<u2")
        self._count = np.zeros(SLOTS, dtype="<u8")
        self.size = 0
        self.dropped = 0
        self.next_tick = 0
        self._last: tuple[Array, int] | None = None
        self._sealed = False

    @property
    def nbytes(self) -> int:
        return self._x.nbytes + self._mask.nbytes + self._count.nbytes

    @property
    def total(self) -> int:
        return int(self._count[: self.size].sum())

    @property
    def conflicted(self) -> bool:
        return any(int(mask).bit_count() > 1 for mask in self._mask[: self.size])

    @property
    def active(self) -> int:
        return int(np.bitwise_or.reduce(self._mask[: self.size], initial=0))

    def _insert(self, feature: Array, context: int) -> None:
        bit = 1 << context
        found = np.flatnonzero(np.all(self._x[: self.size] == feature, axis=(1, 2)))
        if len(found):
            k = int(found[0])
            self._mask[k] |= bit
            self._count[k] += 1
            if not self.merge and k != self.size - 1:
                order = [*range(k), *range(k + 1, self.size), k]
                for block in (self._x, self._mask, self._count):
                    block[: self.size] = block[order]
            return
        if self.size == SLOTS:
            if self.merge:
                self._merge_or_stop(feature, bit)
                return
            self.dropped += int(self._count[0])
            for block in (self._x, self._mask, self._count):
                block[:-1] = block[1:]
            self.size -= 1
        k = self.size
        self._x[k] = feature
        self._mask[k] = bit
        self._count[k] = 1
        self.size += 1

    def _merge_or_stop(self, feature: Array, bit: int) -> None:
        # Fixed-size scratch. Restrict Ward's merge cost to identical sets of possible contexts.
        z = np.concatenate((self._x, feature[None]))
        labels = np.append(self._mask, bit)
        counts = np.append(self._count, np.uint64(1))
        f = counts.astype(np.float64)
        a = z.reshape(SLOTS + 1, -1)
        q = np.einsum("ij,ij->i", a, a)
        distances = np.maximum(0.0, q[:, None] + q[None, :] - 2 * (a @ a.T))
        costs = distances * (f[:, None] * f[None, :]) / (f[:, None] + f[None, :])
        costs[~np.triu(labels[:, None] == labels[None, :], 1)] = np.inf
        i, j = divmod(int(np.argmin(costs)), SLOTS + 1)
        if not np.isfinite(costs[i, j]):
            self.dropped += 1
            return
        self._x[i] = (f[i] * z[i] + f[j] * z[j]) / (f[i] + f[j])
        self._count[i] = counts[i] + counts[j]
        if j < SLOTS:
            self._x[j] = feature
            self._mask[j] = bit
            self._count[j] = 1

    def observe(self, choice: Choice, body: Array, previous_correct: bool | None) -> None:
        if (
            self._sealed
            or choice.detached
            or choice.tick != self.next_tick
            or self.next_tick >= MAX_TICK - 1
            or not 0 <= choice.context < 8
            or (self._last is None) != (previous_correct is None)
            or (previous_correct is not None and type(previous_correct) is not bool)
        ):
            raise ValueError("need a continuous, attached stream with exactly one delayed response")
        feature = _ensure_feature(encode(body))
        if previous_correct and self._last is not None:
            self._insert(*self._last)
        self._last = (feature, choice.context)
        self.next_tick += 1

    def cues(self, body: Array) -> tuple[int, ...]:
        return self._nearest(_ensure_feature(encode(body)))

    def _nearest(self, query: Array) -> tuple[int, ...]:
        if not self.size:
            return (0,) * (SITES + 1)
        delta = self._x[: self.size] - query
        d = np.einsum("ijk,ijk->ij", delta, delta)
        scores = np.column_stack([d.sum(axis=1), d])
        # Include ties. A slot's numeric position never resolves conflicting evidence.
        common = scores <= scores.min(axis=0) + 1e-10
        return tuple(
            int(v)
            for v in np.bitwise_or.reduce(np.where(common, self._mask[: self.size, None], 0), axis=0)
        )

    def _resolve(self, hints: tuple[int, ...], votes: dict[int, int]) -> Recall:
        yes = tuple(_action(votes, mask) for mask in hints[1:])
        picked = next((v for v in (0, 1) if yes.count(v) >= 2), None)
        return Recall(_action(votes, hints[0]), picked, _action(votes, self.active), yes)

    def checkpoint(self, agent: AuditSession) -> bytes:
        if self.next_tick != agent.next_tick or self.next_tick < 2:
            raise ValueError("different snapshot clock")
        snapshot = agent.checkpoint()
        record = (
            HEADER.pack(
                b"AC01",
                int(self.merge),
                SITES,
                self.size,
                DIM,
                self.next_tick,
                self.dropped,
                len(snapshot),
            )
            + snapshot
        )
        chunks = [record]
        for i in range(self.size):
            chunks.extend((ENTRY.pack(int(self._mask[i]), int(self._count[i])), self._x[i].tobytes()))
        raw = b"".join(chunks)
        if len(raw) > MAX_PAYLOAD - 32:
            raise ValueError("memory limit")
        return hashlib.sha256(raw).digest() + raw


class FrozenRecall:
    """A restored snapshot can be queried. No pending response is credited or resumed here."""

    def __init__(self, model: Array, raw: bytes):
        if (
            not 32 + HEADER.size <= len(raw) <= MAX_PAYLOAD
            or hashlib.sha256(raw[32:]).digest() != raw[:32]
        ):
            raise ValueError("damaged memory or length")
        tag, merge, sites, n, width, tick, dropped, size = HEADER.unpack_from(raw, 32)
        start = 32 + HEADER.size
        if (
            tag != b"AC01"
            or merge not in (0, 1)
            or sites != SITES
            or width != DIM
            or n > SLOTS
            or not 2 <= tick < MAX_TICK
            or dropped >= tick
            or len(raw) != start + size + n * (ENTRY.size + VECTOR)
        ):
            raise ValueError("invalid frozen storage")
        bank = Associations(merge=bool(merge))
        pos = start + size
        for i in range(n):
            label, count = ENTRY.unpack_from(raw, pos)
            pos += ENTRY.size
            if not label or not 1 <= count < tick:
                raise ValueError("impossible training history")
            cue = np.frombuffer(raw[pos : pos + VECTOR], dtype="<f4").reshape((SITES, DIM))
            if not (np.abs(cue) <= 10).all():
                raise ValueError("corrupt feature")
            bank._x[i] = cue
            bank._mask[i] = label
            bank._count[i] = count
            pos += VECTOR
        bank.next_tick, bank.size, bank.dropped = tick, n, dropped
        bank._sealed = True
        if bank.total + bank.dropped >= tick:
            raise ValueError("future credit")
        self._agent = AuditSession.restore(model, raw[start : start + size])
        self._bank = bank
        if self.checkpoint() != raw:
            raise ValueError("inconsistent frozen memory")

    def checkpoint(self) -> bytes:
        return self._bank.checkpoint(self._agent)

    def query(self, reading: Array, body: Array) -> Recall:
        hints = self._bank.cues(body)
        votes = {i: self._agent.recall(reading, i) for i in _members(self._bank.active)}
        return self._bank._resolve(hints, votes)
