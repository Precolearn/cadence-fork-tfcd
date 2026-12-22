"""Immutable, incrementally built separation tables for one-second classifiers."""

from __future__ import annotations

import ctypes as ct
import weakref
from functools import lru_cache

import numpy as np

from .artifacts import BIN, HOME, digest
from .pulse import Memory, Search


@lru_cache(maxsize=1)
def library() -> ct.CDLL:
    names = ("libtfcd_delta.so", "bin/tfcd_delta.h", "bin/tfcd_pulse.h")
    if (BIN / "delta.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / n)}  {n}" for n in names
    ]:
        raise ValueError("different incremental classifier")
    lib = ct.CDLL(str((HOME / names[0]).resolve(strict=True)))
    p = ct.c_void_p
    lib.tfcd_delta_stage.argtypes = [p, ct.c_int, p, ct.c_size_t, p, ct.c_size_t]
    lib.tfcd_delta_stage.restype = p
    lib.tfcd_delta_stats.argtypes = [p, p, p, p]
    lib.tfcd_delta_stats.restype = ct.c_int
    lib.tfcd_delta_drop.argtypes = [p]
    lib.tfcd_delta_drop.restype = None
    lib.tfcd_delta_searchable.argtypes = [p]
    lib.tfcd_delta_searchable.restype = p
    lib.tfcd_delta_check.argtypes = [p]
    lib.tfcd_delta_check.restype = ct.c_int
    lib.tfcd_pulse_search.argtypes = [p, p, ct.c_int, p]
    lib.tfcd_pulse_search.restype = ct.c_int
    return lib


class Delta(Search):
    """Stage a new native bank, retaining no pointer into the previous bank."""

    def __init__(self, memory: Memory, previous: Delta | None = None, word: str | None = None):
        memory.pack()
        self.names = memory.book.names
        self.lessons = memory.book.lessons
        pos = -1
        if previous is not None:
            if (
                word not in self.names
                or self.lessons != previous.lessons + 1
                or self.names[: len(previous.names)] != previous.names
            ):
                raise ValueError("an update must append one lesson")
            assert word is not None
            pos = self.names.index(word)
        elif word is not None:
            raise ValueError("no previous separation table")
        counts = np.array(memory.lengths(), dtype=np.uint8)
        matrix = np.ascontiguousarray(np.vstack(tuple(memory.clips.values())), dtype=np.int16)
        self.size = len(matrix)
        self.full_pairs = (self.size**2 - sum(int(n) ** 2 for n in counts)) // 2
        self._lib = library()
        self._snapshot: int = self._lib.tfcd_delta_stage(
            previous._snapshot if previous else None,
            pos,
            matrix.ctypes.data,
            self.size,
            counts.ctypes.data,
            len(counts),
        )
        if not self._snapshot:
            raise ValueError("incompatible pulse update")
        self._release = weakref.finalize(self, self._lib.tfcd_delta_drop, self._snapshot)
        self._bank = self._lib.tfcd_delta_searchable(self._snapshot)
        pairs, dirty, capacity = ct.c_uint32(), ct.c_uint32(), ct.c_uint32()
        if not self._bank or self._lib.tfcd_delta_stats(
            self._snapshot, ct.byref(pairs), ct.byref(dirty), ct.byref(capacity)
        ):
            raise RuntimeError("unreadable pulse update")
        self.setup_pairs = pairs.value
        self.dirty = dirty.value
        self.native_bytes = capacity.value
        if not (0 <= self.setup_pairs <= self.full_pairs and 5 <= self.dirty <= self.size):
            raise RuntimeError("invalid table size")

    def crosscheck(self) -> None:
        if self._lib.tfcd_delta_check(self._snapshot):
            raise RuntimeError("inconsistent incremental separation")
