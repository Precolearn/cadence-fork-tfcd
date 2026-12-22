"""Independently gated local feedback for bounded event streams, outside S1."""

from __future__ import annotations

import ctypes as ct
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .artifacts import BIN, HOME, digest
from .certificates import Array, E, Graph, _outward
from .regions import LIMIT, _founders, kernel

EPSILON = 2.0**-30
SIZES = (4, 8, 16, 32, 64)
WEIGHT = Fraction(1, 256)
U8 = NDArray[np.uint8]
Point = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Envelope:
    weighted: Fraction
    local: Fraction
    reduced: Fraction


@lru_cache(maxsize=4)
def _graph(index: int) -> Graph:
    return kernel(index, Fraction(0)).graph


@lru_cache(maxsize=1)
def envelope() -> Envelope:
    """Bound any pattern of up to four incoming gates, including directed cycles."""
    solvers = [kernel(i, Fraction(0)) for i in range(4)]
    # The common pure-input coordinate has weight one in every tile.
    diagonals = [tuple(Fraction(v, s.weighted.diagonal[0]) for v in s.weighted.diagonal) for s in solvers]
    peer = [max(d[j] for d in diagonals) for j in (65, 66)]
    # The local bound includes both the association and the two output rows.
    q = max(s.weighted.q_upper for s in solvers)
    for s, d in zip(solvers, diagonals, strict=True):
        # Only the association rows acquire extra terms. Bound the actual
        # dyadic product, including the old local feedback and every peer.
        for i, (r, x) in enumerate(zip(_outward(s.graph.r), _outward(s.graph.source), strict=True)):
            total = sum(int(v) for v in x) + sum(
                int(w) * (d[65 + j] + 4 * WEIGHT * peer[j]) for j, w in enumerate(r)
            )
            q = max(q, total / (2 * E * d[1 + i]))
    local = max(s.motor.c_upper for s in solvers)
    reduced = local * (1 + 4 * WEIGHT)
    if q >= 1 or reduced > LIMIT:
        raise ArithmeticError("uncertified spatial feedback")
    return Envelope(q, local, reduced)


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    expected = ["libtfcd_mesh.so", "libtfcd_s1.so"]
    if (BIN / "mesh.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / name)}  {name}" for name in expected
    ]:
        raise ValueError("different lattice kernel")
    lib = ct.CDLL(str((HOME / expected[0]).resolve(strict=True)))
    p, u = ct.c_void_p, ct.c_uint32
    lib.tfcd_mesh_bytes.argtypes = [u]
    lib.tfcd_mesh_bytes.restype = ct.c_size_t
    lib.tfcd_mesh_step.argtypes = [u, p, p, ct.c_size_t, p, u, p, p, p, u, p]
    lib.tfcd_mesh_step.restype = ct.c_int32
    return lib


@dataclass(frozen=True, slots=True)
class Work:
    rounds: int
    evaluations: int
    writes: int
    peak: int
    changed: int


def neighbors(side: int) -> U8:
    if type(side) is not int or side not in SIZES:
        raise ValueError("side must be 4, 8, 16, 32 or 64")
    i = np.arange(side * side)
    return np.asarray(
        (i % side != 0) + 2 * (i % side != side - 1) + 4 * (i >= side) + 8 * (i < side * (side - 1)),
        dtype=np.uint8,
    )


class Mesh:
    """One owner per grid. A commit changes inputs and/or receiver masks atomically to callers."""

    def __init__(self, side: int = 32, *, links: bytes | None = None, dense: bool = False):
        self._allowed = neighbors(side)
        self._side = side
        n = side**2
        if type(dense) is not bool:
            raise ValueError("unknown traversal")
        self._dense = dense
        self._lock = threading.Lock()
        self._failed = False
        self._mask = self._allowed.copy()
        if links is not None:
            if type(links) is not bytes or len(links) != n:
                raise ValueError("wrong link count")
            self._mask[:] = np.frombuffer(links, dtype=np.uint8)
            if np.any(self._mask & ~self._allowed):
                raise ValueError("invalid external edge")
        self.bounds = envelope()
        self._lib = _library()
        self._models = _founders()
        self._inputs = np.zeros((n, 4), dtype=np.float64)
        self._m = np.zeros((n, 2), dtype=np.float64)
        self._stats = np.empty(5, dtype=np.uint64)
        count = self._lib.tfcd_mesh_bytes(side)
        if not count or count % 8 or count > 1024 * n or self._models.shape != (4, 1346):
            raise ValueError("lattice ABI mismatch")
        self._storage = np.empty(count // 8, dtype=np.uint64)
        self.initial = self._apply(np.arange(n, dtype=np.uint32), True)

    @property
    def side(self) -> int:
        return self._side

    @property
    def buffer_bytes(self) -> int:
        """Retained per-instance numeric arrays, excluding shared model parameters."""
        return sum(
            arr.nbytes
            for arr in (self._allowed, self._inputs, self._m, self._mask, self._storage, self._stats)
        )

    def _healthy(self) -> None:
        if self._failed:
            raise RuntimeError("retire failed instance")

    @property
    def links(self) -> bytes:
        with self._lock:
            self._healthy()
            return self._mask.tobytes()

    def motors(self) -> Array:
        with self._lock:
            self._healthy()
            return self._m.copy()

    def _apply(self, indices: NDArray[np.uint32], initial: bool = False) -> Work:
        # Keep every temporary alive while ctypes releases the GIL.
        rows = self._inputs[indices]
        flags = self._mask[indices]
        rc = self._lib.tfcd_mesh_step(
            self.side,
            self._models.ctypes.data,
            self._storage.ctypes.data,
            self._storage.nbytes,
            self._m.ctypes.data,
            len(indices),
            indices.ctypes.data,
            rows.ctypes.data,
            flags.ctypes.data,
            (2 if initial else 0) + int(self._dense),
            self._stats.ctypes.data,
        )
        if rc:
            raise ArithmeticError(f"rejected lattice update ({rc})")
        result = Work(*(int(i) for i in self._stats))
        self._failed = False
        return result

    def step(self, changes: Mapping[int, Point], links: Mapping[int, int] | None = None) -> Work:
        """Set raw voltages and incoming W/E/N/S gates only at the specified cells."""
        with self._lock:
            self._healthy()
            update = dict(changes)
            masks = {} if links is None else dict(links)
            touched = update.keys() | masks.keys()
            if not touched:
                return Work(0, 0, 0, 0, 0)
            if any(type(i) is not int or not 0 <= i < len(self._mask) for i in (*update, *masks)):
                raise ValueError("invalid region")
            if any(
                type(bits) is not int or bits < 0 or bits & ~int(self._allowed[i])
                for i, bits in masks.items()
            ):
                raise ValueError("external or malformed incoming link")
            if any(
                type(row) is not tuple
                or len(row) != 4
                or any(type(v) not in (int, float) or not -4 <= v <= 4 for v in row)
                for row in update.values()
            ):
                raise ValueError("four finite bounded source voltages required")
            ids = np.asarray(sorted(touched), dtype=np.uint32)
            self._failed = True
            for i, row in update.items():
                self._inputs[i] = row
            for i, bits in masks.items():
                self._mask[i] = bits
            return self._apply(ids)

    def residual(self) -> float:
        """Independent full evaluation. No native queue, activation, stored offers or cached emissions."""

        def phi(a: Array) -> Array:
            return np.asarray(np.tanh(a / 2) * np.where(a < 0, 0.1, 1.0), dtype=np.float64)

        with self._lock:
            self._healthy()
            positions = np.arange(len(self._m))
            kinds = positions % 2 + 2 * ((positions // self.side) % 2)
            motor = phi(self._m)
            z = motor.copy()
            for k, off in enumerate((-1, 1, -self.side, self.side)):
                i = positions[(self._mask & (1 << k)) != 0]
                z[i] += motor[i + off] / 256
            updated = np.empty_like(self._m)
            for k in range(4):
                g = _graph(k)
                sel = kinds == k
                h = phi(self._inputs[sel]) @ g.source.T + z[sel] @ g.r.T + g.association_bias
                updated[sel] = phi(h) @ g.w.T + g.motor_bias
            return float(np.linalg.norm(updated - self._m, axis=1).max())
