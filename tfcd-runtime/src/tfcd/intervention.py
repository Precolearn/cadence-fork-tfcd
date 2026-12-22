"""Simulation-only intervention requests. No command is connected to an actuator."""

from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .certificates import Array
from .session import _storage

LIBRARY = Path(__file__).with_name("libtfcd_ans.so")


_DRAW = ct.CFUNCTYPE(ct.c_uint32)


def _nibble() -> int:
    try:
        return os.urandom(1)[0] & 15
    except BaseException:
        return 16


_FRESH = _DRAW(_nibble)


class Tier(IntEnum):
    CALM = 0
    MICRO = 1
    CONFIRMED = 2


@dataclass(frozen=True, slots=True)
class Request:
    simulation_key: int
    tier: Tier
    progress: float
    authorized_pair_count: int
    evidence: bool
    trace: bytes


def _state(seed: int, domain: int) -> list[int]:
    state = np.random.PCG64([seed, domain]).state["state"]
    return [(int(state[name]) >> shift) % 2**64 for name in ("state", "inc") for shift in (0, 64)]


class Interventions:
    """Carry the ordinal forward on restart. Reproducible draws are for offline replay only."""

    _lib: ct.CDLL

    def __init__(
        self,
        seed: int,
        *,
        spent: int = 0,
        randomize: bool = True,
        library: Path = LIBRARY,
        null_windows: bool = False,
    ) -> None:
        if type(randomize) is not bool or type(null_windows) is not bool:
            raise ValueError("randomization switch must be explicit")
        self._initialize(seed, spent, library, 3 if null_windows else 2)
        if randomize:
            self._lib.tfcd_ans_tick_random.argtypes = [ct.c_void_p] * 3 + [_DRAW]
            self._randomize = True

    def _initialize(self, seed: int, spent: int, library: Path, arm: int) -> None:
        lib = ct.CDLL(str(library.resolve(strict=True)))
        lib.tfcd_ans_size.argtypes = [ct.c_uint32]
        lib.tfcd_ans_size.restype = ct.c_uint64
        p = ct.c_void_p
        lib.tfcd_ans_init.argtypes = [p, ct.c_size_t, p, ct.c_uint64, ct.c_uint32]
        lib.tfcd_ans_tick.argtypes = [p, p, p]
        if [lib.tfcd_ans_size(i) for i in (2, 3, 5)] != [24, 24, 0x54464344414E5303]:
            raise RuntimeError("unsupported ANS ABI")
        if (
            type(spent) is not int
            or type(seed) is not int
            or not 0 <= spent < lib.tfcd_ans_size(4)
            or not 0 <= seed < 2**64
        ):
            raise ValueError("invalid ordinal or stream id")
        self._randomize = False
        self._retired = False
        self._lib = lib
        self._arena = _storage(lib.tfcd_ans_size(0))
        self._output = np.empty(24, dtype=np.uint64)
        initial = np.array(_state(seed, 111) + _state(seed, 300801), dtype="<u8")
        if lib.tfcd_ans_init(self._arena.ctypes.data, len(self._arena), initial.ctypes.data, spent, arm):
            raise RuntimeError("initialization failed")

    @property
    def arena_bytes(self) -> int:
        return len(self._arena)

    def _step(self, sample: Array) -> NDArray[np.uint64]:
        x = np.ascontiguousarray(sample, dtype="<f8")
        if self._retired or x.shape != (24,):
            self._retired = True
            raise ValueError("retired session or invalid sample size")
        self._retired = True
        args = (self._arena.ctypes.data, x.ctypes.data, self._output.ctypes.data)
        rc = (
            self._lib.tfcd_ans_tick_random(*args, _FRESH)
            if self._randomize
            else self._lib.tfcd_ans_tick(*args)
        )
        if rc:
            raise ValueError("invalid reading, missing randomness or exhausted intervention horizon")
        self._retired = False
        return self._output

    def observe(self, sample: Array) -> Request:
        values = self._step(sample)
        return Request(
            int(values[1]),
            Tier(values[4]),
            float(values.view("<f8")[10]),
            int(values[22]),
            bool(values[23]),
            values.tobytes(),
        )
