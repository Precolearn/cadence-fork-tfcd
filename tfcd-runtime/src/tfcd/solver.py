"""Offline interface to the same two-dimensional solver used by S1."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from .certificates import Array, Graph, motor_2d_block_certificate, weighted_linf_certificate

LIBRARY: Final = Path(__file__).with_name("libtfcd_s1.so")


@dataclass(frozen=True, slots=True)
class Solution:
    voltage: Array
    activation: Array
    previous_motor: Array
    steps: Array


class MotorSolver:
    """Certify once at publication. Buffers used for batch diagnostics live outside S1."""

    def __init__(self, graph: Graph, *, library: Path = LIBRARY, width: int | None = None) -> None:
        self.graph = graph
        self.weighted = weighted_linf_certificate(graph)
        self.motor = motor_2d_block_certificate(graph)
        if not self.weighted.certified or not self.motor.certified or self.motor.c_upper * 100 > 66:
            raise ValueError("graph is outside this solver's certified contraction envelope")
        self._width = graph.source.shape[1] if width is None else width
        if not 1 <= self._width <= min(285, graph.source.shape[1]):
            raise ValueError("invalid active width")
        self._coefficients = (
            np.ascontiguousarray(graph.source[:, : self._width]),
            graph.w,
            graph.r,
            np.r_[graph.association_bias, graph.motor_bias],
        )
        self._lib = ct.CDLL(str(library.resolve(strict=True)))
        self._lib.tfcd_solve_batch.argtypes = [ct.c_size_t, ct.c_size_t] + [ct.c_void_p] * 6
        self._lib.tfcd_solve_batch.restype = ct.c_int
        self._lib.tfcd_emit.argtypes = [ct.c_void_p, ct.c_size_t]
        self._lib.tfcd_emit.restype = ct.c_int

    def solve(self, readings: Array) -> Solution:
        """Other pure sources are silent. An unqualified row rejects the batch."""
        obs = np.ascontiguousarray(np.atleast_2d(readings), dtype=np.float64)
        count = len(obs)
        if (
            obs.ndim != 2
            or not 1 <= count <= 100000
            or obs.shape[1] != self._width
            or not np.isfinite(obs).all()
        ):
            raise ValueError("invalid sensor matrix")
        output = np.empty((count, 69))
        args = (obs, *self._coefficients, output)
        status = self._lib.tfcd_solve_batch(count, self._width, *(x.ctypes.data for x in args))
        if status != 0 or not np.isfinite(output).all():
            raise ArithmeticError(f"unqualified motor solve ({status})")
        voltage = output[:, :66].copy()
        emission = voltage.copy()
        if self._lib.tfcd_emit(emission.ctypes.data, emission.size) != 0:
            raise ArithmeticError("activation failed")
        return Solution(voltage, emission, output[:, 66:68].copy(), output[:, 68].copy())
