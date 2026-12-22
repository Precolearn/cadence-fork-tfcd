"""Deterministic single-owner host for offline audits. Hard timing uses the native host."""

from __future__ import annotations

import ctypes as ct
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .certificates import Array, Graph, motor_2d_block_certificate, weighted_linf_certificate
from .solver import LIBRARY

ABI = 0x5446434400030002
_UINT = ct.c_uint64
_PTR = ct.c_void_p
_U32 = ct.c_uint32


def check_model(packed: Array) -> None:
    """Check the autonomous four-source kernel, including its entire update envelope."""
    if packed.shape != (1346,) or packed.dtype != np.float64 or not np.isfinite(packed).all():
        raise ValueError("invalid model")
    if np.max(np.abs(packed[:256])) >= 2 or np.max(np.abs(packed[512:578])) > 128:
        raise ValueError("source weights or offsets outside the runtime envelope")
    graph = Graph(
        np.full((64, 4), 2.0),
        packed[256:384].reshape(2, 64),
        packed[384:512].reshape(2, 64).T,
        packed[514:578],
        packed[512:514],
    )
    bound = motor_2d_block_certificate(graph)
    if not weighted_linf_certificate(graph).certified or not bound.certified or bound.c_upper * 100 > 66:
        raise ValueError("unqualified contraction")
    p = packed[578:].reshape(64, 12)
    if np.max(np.abs(p)) > 1 or np.max(abs(p.T @ p - np.eye(12))) > 1e-10:
        raise ValueError("invalid projection")


def native(source: Path) -> ct.CDLL:
    lib = ct.CDLL(str(source.resolve(strict=True)))
    lib.tfcd_abi.restype = _UINT
    lib.tfcd_size.argtypes = [_U32]
    lib.tfcd_size.restype = ct.c_size_t
    lib.tfcd_initialize.argtypes = [_PTR] * 3
    lib.tfcd_queue_depth.argtypes = [_PTR]
    lib.tfcd_queue_depth.restype = _UINT
    lib.tfcd_recall.argtypes = [_PTR, _PTR, _PTR, _U32]
    lib.tfcd_filter.argtypes = [_PTR, _U32, _PTR]
    lib.tfcd_checkpoint.argtypes = [_PTR] * 4 + [ct.c_size_t, _U32]
    lib.tfcd_begin.argtypes = [_PTR] * 4 + [_UINT] * 6 + [_U32, _PTR]
    lib.tfcd_seal.argtypes = [_PTR, _UINT, _UINT, _U32, _PTR]
    lib.tfcd_microstep.argtypes = [_PTR] * 3 + [ct.c_size_t, _UINT, _U32, _PTR]
    lib.tfcd_submit.argtypes = [_PTR, _PTR, _U32]
    lib.tfcd_rehearse.argtypes = [_PTR, _PTR, ct.c_size_t, _UINT]
    if lib.tfcd_abi() != ABI or [lib.tfcd_size(i) for i in (3, 4, 5)] != [1346 * 8, 128, 64]:
        raise RuntimeError("native library and host versions differ")
    return lib


def _storage(length: int) -> NDArray[np.uint8]:
    if not 1 <= length <= 2**22:
        raise ValueError("invalid arena request")
    raw = np.zeros(length + 63, dtype=np.uint8)
    offset = -raw.ctypes.data % 64
    return raw[offset : offset + length]


@dataclass(frozen=True, slots=True)
class Choice:
    tick: int
    action: int
    mode: int
    local: bool
    version: int
    source_ns: int | None
    stamp_ns: int
    margin: float
    iterations: int
    raw: bytes
    detached: bool

    @property
    def context(self) -> int:
        return int.from_bytes(self.raw[40:48], "little")


def _time(value: int) -> int:
    if type(value) is not int or not 0 < value < 2**64:
        raise ValueError("invalid time")
    return value


class AuditSession:
    """Use one thread. Any rejected kernel call invalidates the host until a fresh start."""

    def __init__(
        self, packed: Array, *, tau_ns: int = 8_000_000, library: Path = LIBRARY, guarded: bool = False
    ) -> None:
        if packed.shape != (1346,) or packed.dtype != np.float64:
            raise ValueError("one flat binary64 model required")
        self._model = np.frombuffer(packed.tobytes(), dtype="<f8")
        check_model(self._model)
        self._lib = native(library)
        self._tau = _time(tau_ns)
        self._arenas = tuple(_storage(self._lib.tfcd_size(i)) for i in range(3))
        self._channel, self._actor, self._teacher = (a.ctypes.data for a in self._arenas)
        self._poison = False
        self._detached = False
        self._require(self._lib.tfcd_initialize(self._channel, self._actor, self._teacher) == 0)
        self._tick = 0
        self._length = 2**63
        self._stamp = 0
        self._last_action: int | None = None
        if type(guarded) is not bool:
            raise ValueError("explicit guard switch required")
        if guarded:
            self._filter(1)

    def _filter(self, enable: int) -> tuple[bool, int, int]:
        data = np.zeros(3, "<u8")
        self._require(self._lib.tfcd_filter(self._teacher, enable, data.ctypes.data) == 0)
        return bool(data[0]), int(data[1]), int(data[2])

    @property
    def write_filter(self) -> tuple[bool, int, int]:
        """Enabled, accepted and withheld positive writes (excluding rehearsal)."""
        return self._filter(0)

    def recall(self, reading: Array, context: int) -> int:
        """Offline query of the last actor-visible state, with an explicit context cue."""
        self._require(not self._poison)
        values = np.ascontiguousarray(reading, dtype="<f8")
        if values.shape != (4,) or type(context) is not int or not 0 <= context < 8:
            raise ValueError("invalid recall query")
        result = int(
            self._lib.tfcd_recall(self._actor, self._model.ctypes.data, values.ctypes.data, context)
        )
        if result not in (0, 1):
            raise ValueError("no matching frozen context")
        return result

    @property
    def last_action(self) -> int | None:
        return self._last_action

    @property
    def next_tick(self) -> int:
        return self._tick

    @property
    def last_stamp_ns(self) -> int:
        return self._stamp

    @property
    def pending(self) -> int:
        return int(self._lib.tfcd_queue_depth(self._channel))

    def checkpoint(self) -> bytes:
        """Called by the exclusive host after update(). Never called by the timed actor."""
        self._require(not self._poison)
        words = np.zeros(8192, dtype="<u8")
        n = self._lib.tfcd_checkpoint(
            self._channel, self._actor, self._teacher, words.ctypes.data, len(words), 0
        )
        if not 4 <= n <= len(words):
            raise ValueError("checkpoint requires a drained, attached session and completed feedback")
        body = hashlib.sha256(self._model.tobytes()).digest() + words[:n].tobytes()
        return hashlib.sha256(body).digest() + body

    @classmethod
    def restore(cls, packed: Array, payload: bytes, *, library: Path = LIBRARY) -> AuditSession:
        """Restore the original logical clock. Never redate an old publication as fresh."""
        if (
            not 96 <= len(payload) <= 64 + 8192 * 8
            or len(payload) % 8
            or hashlib.sha256(payload[32:]).digest() != payload[:32]
            or hashlib.sha256(packed.tobytes()).digest() != payload[32:64]
        ):
            raise ValueError("bad checkpoint or wrong founder")
        words = np.frombuffer(payload[64:], dtype="<u8").copy()
        a = cls(packed, tau_ns=int(words[3]), library=library)
        n = a._lib.tfcd_checkpoint(a._channel, a._actor, a._teacher, words.ctypes.data, len(words), 1)
        if n != len(words):
            raise ValueError("invalid checkpoint structure")
        a._tick, a._stamp = int(words[1]), int(words[2])
        a._last_action = int(words[5])
        return a

    def _require(self, ok: bool) -> None:
        if self._poison or not ok:
            self._poison = True
            raise RuntimeError("invalid native session, withdraw all output")

    def observe(
        self,
        reading: Array,
        last_reward: bool | None,
        *,
        release_ns: int,
        entered_ns: int,
        stamp_ns: int,
    ) -> Choice:
        self._require(not self._poison)
        values = np.ascontiguousarray(reading, dtype="<f8")
        if (
            values.shape != (4,)
            or (_time(release_ns) > _time(entered_ns))
            or not self._stamp <= entered_ns <= _time(stamp_ns)
            or (self._tick == 0 and last_reward is not None)
            or (self._tick > 0 and type(last_reward) is not bool)
        ):
            raise ValueError("one ordered observation and previous feedback required")
        frame = np.empty(16, dtype="<u8")
        status = self._lib.tfcd_begin(
            self._channel,
            self._actor,
            self._model.ctypes.data,
            values.ctypes.data,
            self._tick,
            self._length,
            release_ns,
            entered_ns,
            2 if last_reward is None else int(last_reward),
            self._tau,
            1,
            frame.ctypes.data,
        )
        self._require(status == 0)
        self._require(self._lib.tfcd_seal(self._actor, stamp_ns, self._tau, 1, frame.ctypes.data) == 0)
        self._detached = bool(frame[12] == 2)
        self._tick += 1
        self._stamp = stamp_ns
        self._last_action = int(frame[11])
        return Choice(
            self._tick - 1,
            int(frame[11]),
            int(frame[6]),
            bool(frame[12]),
            int(frame[0]),
            int(frame[2]) or None,
            stamp_ns,
            float(frame.view("<f8")[14]),
            int(frame[8]),
            frame.tobytes(),
            self._detached,
        )

    def update(self, *, replay: int = 0, publish: bool = True) -> bytes | None:
        """Consume at most one event. Deterministic replay has no physical time claim."""
        self._require(not self._poison)
        if type(replay) is not int or not 0 <= replay <= 256 or type(publish) is not bool:
            raise ValueError("invalid work budget")
        if self._detached:
            raise RuntimeError("lost feedback, use local observations only until a fresh session")
        record = np.empty(8, "<u8")
        model = self._model.ctypes.data
        ready = self._lib.tfcd_microstep(
            self._channel, self._teacher, model, 1, self._length, 0, record.ctypes.data
        )
        self._require(ready in (0, 1))
        if ready == 1:
            self._require(self._lib.tfcd_submit(self._channel, self._teacher, int(publish)) == 0)
        if replay:
            self._require(self._lib.tfcd_rehearse(self._teacher, model, 1, replay) in (0, 2))
        return record.tobytes() if ready else None
