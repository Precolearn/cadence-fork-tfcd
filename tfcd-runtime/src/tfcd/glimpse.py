"""Frozen, integer-equivalent motion recognition. Label-only modes never supply confidence."""

from __future__ import annotations

import ctypes as ct
import weakref
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .artifacts import BIN, HOME, digest
from .grove import CAP, DEPTH, PER_WORD, VOTERS
from .movement import SECOND, WIDTH, Samples
from .scout import Reader

DENSE, PATHS, EARLY, SQUARED, RANGE = range(5)
VOTES = 6
CODES = VOTES + CAP
RESULT = CODES + WIDTH
Table = NDArray[np.int32]
Labels = NDArray[np.int8]


@lru_cache(maxsize=1)
def library() -> ct.CDLL:
    components = ["libtfcd_glimpse.so", "bin/tfcd_glimpse.h"]
    if (BIN / "glimpse.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / name)}  {name}" for name in components
    ]:
        raise ValueError("motion library integrity check failed")
    lib = ct.CDLL(str((HOME / components[0]).resolve(strict=True)))
    ptr = ct.c_void_p
    lib.tfcd_glimpse_new.argtypes = [ptr, ct.c_size_t]
    lib.tfcd_glimpse_new.restype = ptr
    lib.tfcd_glimpse_free.argtypes = [ptr]
    lib.tfcd_glimpse_free.restype = None
    for op in (lib.tfcd_glimpse_predict, lib.tfcd_glimpse_labels):
        op.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int, ptr, ct.c_size_t]
        op.restype = ct.c_int
    return lib


def snapshot(reader: Reader) -> Table:
    f = reader.forest
    anchor = reader.teacher.landmarks
    words = len(f.words)
    if (
        words > CAP
        or len(f.trees) != (VOTERS if words else 0)
        or VOTERS != 9
        or CAP != 24
        or DEPTH != 9
        or WIDTH != 30
    ):
        raise ValueError("incompatible motion vote format")
    roots = []
    splits: list[int] = []
    for tree in f.trees:
        offset = len(splits) // 4
        if len(tree.nodes) >= CAP * PER_WORD:
            raise ValueError("too many splits")

        def index(v: int, n: int, base: int = offset) -> int:
            if type(v) is not int or not -words <= v < n:
                raise ValueError("invalid local child")
            return v if v < 0 else v + base

        roots.append(index(tree.root, len(tree.nodes)))
        for i, b in enumerate(tree.nodes):
            splits.extend((b.feature, b.boundary, index(b.lo, i), index(b.hi, i)))
    references = [v for row in anchor.points for v in row] if anchor else [0] * 120
    return np.array(
        [words, int(bool(anchor)), len(splits) // 4, *(roots or [-1] * VOTERS), *references, *splits],
        dtype=np.int32,
    )


def check(x: Samples, mode: int) -> None:
    if (
        type(mode) is not int
        or mode not in range(5)
        or not isinstance(x, np.ndarray)
        or x.dtype != np.int16
        or not x.flags.c_contiguous
        or not x.flags.aligned
        or x.ndim != 4
        or not len(x)
        or x.shape[1:] != (SECOND, 3, 3)
    ):
        raise ValueError("invalid mode or unaligned movement sequence")


class Glimpse:
    """An independently owned copy. All construction happens outside the sample path."""

    def __init__(self, reader: Reader) -> None:
        t = snapshot(reader)
        self.words = reader.forest.words
        self._library = library()
        self._model = self._library.tfcd_glimpse_new(t.ctypes.data, t.size)
        if not self._model:
            raise ValueError("invalid integer tree snapshot")
        self._release = weakref.finalize(self, self._library.tfcd_glimpse_free, self._model)

    def detail(self, x: Samples, mode: int = DENSE) -> Table:
        check(x, mode)
        result = np.empty((len(x), RESULT), dtype=np.int32)
        if self._library.tfcd_glimpse_predict(
            self._model, x.ctypes.data, x.size, mode, result.ctypes.data, len(x)
        ):
            raise ValueError("out-of-range accelerometer reading")
        return result

    def labels(self, x: Samples, mode: int = SQUARED) -> Labels:
        check(x, mode)
        result = np.empty(len(x), dtype=np.int8)
        if self._library.tfcd_glimpse_labels(
            self._model, x.ctypes.data, x.size, mode, result.ctypes.data, len(x)
        ):
            raise ValueError("out-of-range accelerometer reading")
        return result

    def names(self, x: Samples, mode: int = SQUARED) -> list[str | None]:
        return [self.words[int(j)] if j >= 0 else None for j in self.labels(x, mode)]
