"""Two exact, independent free-phase tests for the 64 association / 2 motor topology.

All input weights are binary64 values, treated as exact dyadic numbers. Real-arithmetic
bounds apply to sigmoid voltage dynamics with dt=slope=gain=1, threshold=0, leak=.1.
The caller supplies a fixed stimulus. A nudged lesson needs its own qualification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Grid = tuple[tuple[int, ...], ...]
E: Final = 1 << 30
D: Final = 1 << 64
LIMIT: Final = Fraction(1, 10**7)


class Neuron(Protocol):
    @property
    def dt(self) -> float: ...
    @property
    def slope(self) -> float: ...
    @property
    def threshold(self) -> float: ...
    @property
    def gain(self) -> float: ...
    @property
    def leak(self) -> float: ...
    @property
    def adaptation(self) -> object | None: ...


class Topology(Protocol):
    @property
    def n(self) -> int: ...
    @property
    def populations(self) -> Mapping[str, object]: ...
    @property
    def pre(self) -> object: ...
    @property
    def post(self) -> object: ...


class BrainView(Protocol):
    @property
    def neuron_model(self) -> Neuron: ...
    @property
    def connectome(self) -> Topology: ...
    @property
    def apical(self) -> object | None: ...
    @property
    def bias(self) -> Array: ...
    @property
    def weights(self) -> Array: ...


def _readonly(a: Array, shape: tuple[int, ...]) -> Array:
    if a.shape != shape or a.dtype != np.dtype(np.float64) or not np.isfinite(a).all():
        raise ValueError(f"expected finite binary64 array of shape {shape}")
    # Bytes as backing storage prevent a subsequent setflags(write=True).
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(shape)


@dataclass(frozen=True, slots=True, eq=False)
class Graph:
    """Rows are postsynaptic. S contains every source, including currently silent inputs."""

    source: Array
    w: Array
    r: Array
    association_bias: Array
    motor_bias: Array

    def __post_init__(self) -> None:
        if self.source.ndim != 2 or self.source.shape[1] < 1:
            raise ValueError("nonempty source matrix required")
        for name, shape in (
            ("source", (64, self.source.shape[1])),
            ("w", (2, 64)),
            ("r", (64, 2)),
            ("association_bias", (64,)),
            ("motor_bias", (2,)),
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name), shape))

    @classmethod
    def from_cadence(cls, brain: BrainView) -> Graph:
        """Extract an unmodified upstream CPU brain without changing any upstream API."""
        model = brain.neuron_model
        if (
            model.dt,
            model.slope,
            model.threshold,
            model.gain,
            model.leak,
            model.adaptation,
            brain.apical,
        ) != (1.0, 1.0, 0.0, 1.0, 0.1, None, None):
            raise ValueError("unsupported neuron model")
        cc = brain.connectome
        a, m = (np.asarray(cc.populations[k], dtype=np.int64) for k in ("association", "motor"))
        n = int(cc.n)
        free = np.r_[a, m]
        if (
            a.shape != (64,)
            or m.shape != (2,)
            or len(np.unique(free)) != 66
            or free.min() < 0
            or free.max() >= n
            or n > 4096
        ):
            raise ValueError("unsupported populations")
        other = np.setdiff1d(np.arange(n), free)
        bias = np.asarray(brain.bias)
        pre = np.asarray(cc.pre)
        post = np.asarray(cc.post)
        weights = np.asarray(brain.weights)
        if (
            pre.ndim != 1
            or post.shape != pre.shape
            or weights.shape != pre.shape
            or not np.issubdtype(pre.dtype, np.integer)
            or not np.issubdtype(post.dtype, np.integer)
            or not len(pre)
            or min(pre.min(), post.min()) < 0
            or max(pre.max(), post.max()) >= n
            or weights.dtype != np.float64
            or bias.shape != (n,)
            or bias.dtype != np.float64
            or np.any(bias[other] != 0.0)
            or len(np.unique(post.astype(np.int64) * n + pre)) != len(pre)
        ):
            raise ValueError("malformed or duplicate contacts")
        valid = (np.isin(post, a) & ~np.isin(pre, a)) | (np.isin(post, m) & np.isin(pre, a))
        if not np.all(valid):
            raise ValueError("not a reciprocal two-block graph")
        full = np.zeros((n, n), dtype=np.float64)
        full[post, pre] = weights
        return cls(full[np.ix_(a, other)], full[np.ix_(m, a)], full[np.ix_(a, m)], bias[a], bias[m])


@dataclass(frozen=True, slots=True)
class WeightedCertificate:
    certified: bool
    q_upper: Fraction
    diagonal: tuple[int, ...]
    margins: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MotorCertificate:
    certified: bool
    c_upper: Fraction
    w_half_upper: Fraction
    r_half_upper: Fraction

    def forward_bound(self, movement: Fraction, evaluation_error: Fraction = Fraction()) -> Fraction:
        """Bound ||m_new-m*||2 for an inexact evaluation, including a supplied error enclosure."""
        if (
            not self.certified
            or not isinstance(movement, Fraction)
            or not isinstance(evaluation_error, Fraction)
        ):
            raise ValueError("need a strict contraction and rational upper bounds")
        if min(movement, evaluation_error) < 0:
            raise ValueError("bounds must be nonnegative")
        return (self.c_upper * movement + evaluation_error) / (1 - self.c_upper)

    def accepts(self, movement: Fraction, evaluation_error: Fraction = Fraction()) -> bool:
        return self.certified and self.forward_bound(movement, evaluation_error) <= LIMIT

    def fixed_shift(self, drift: Fraction) -> Fraction:
        """Uniform change of the reduced map per update, in the same Euclidean norm."""
        if (
            not self.certified
            or not isinstance(self.c_upper, Fraction)
            or not 0 <= self.c_upper <= Fraction(66, 100)
            or not isinstance(drift, Fraction)
            or drift < 0
        ):
            raise ValueError("unverified map drift or contraction")
        return drift / (1 - self.c_upper)

    def tracking_step(
        self, error: Fraction, drift: Fraction, age_steps: int, evaluation_error: Fraction
    ) -> Fraction:
        """One update of ageTracking in formal/Drift.lean. Age counts missed map updates."""
        if (
            type(age_steps) is not int
            or not 0 <= age_steps < 2**63
            or any(not isinstance(v, Fraction) or v < 0 for v in (error, evaluation_error))
        ):
            raise ValueError("invalid rational error or map age")
        shift = self.fixed_shift(drift)
        return self.c_upper * error + evaluation_error + age_steps * drift + shift


def _outward(a: Array) -> NDArray[np.int64]:
    # ldexp by a positive power of two is exact, ceil dominates each contact.
    if abs(a).max() > 2**20 or a.shape[1] > 4096:
        raise ValueError("outside the checked summation range")
    return np.ceil(np.ldexp(np.abs(a), 30)).astype(np.int64)


def _candidate(s: tuple[int, ...], w: Grid, r: Grid) -> tuple[int, ...]:
    """Choose half the available spectral slack, then solve the 2x2 comparison system."""
    wr = [[sum(w[i][u] * r[u][j] for u in range(64)) for j in range(2)] for i in range(2)]

    def strict(t: int) -> bool:
        a, b = t * t - wr[0][0], t * t - wr[1][1]
        return min(a, b) > 0 and a * b > wr[0][1] * wr[1][0]

    lower, upper = 0, 2 * E
    if not strict(upper):
        return (1,) * 67
    while upper - lower > 1:
        mid = (upper + lower) // 2
        if strict(mid):
            upper = mid
        else:
            lower = mid
    scale = (upper + 2 * E + 1) // 2
    sq = scale * scale
    k = [[int(i == j) * sq - wr[i][j] for j in range(2)] for i in range(2)]
    det = k[0][0] * k[1][1] - k[1][0] * k[0][1]
    rhs = [sq + sum(w[i][u] * (s[u] + scale) for u in range(64)) for i in range(2)]
    m0 = k[1][1] * rhs[0] - k[0][1] * rhs[1]
    m1 = k[0][0] * rhs[1] - k[1][0] * rhs[0]
    assoc = tuple((s[j] + scale) * det + r[j][0] * m0 + r[j][1] * m1 for j in range(64))
    values = (scale * det, *assoc, scale * m0, scale * m1)
    common = gcd(*values)
    return tuple(t // common for t in values)


def weighted_linf_certificate(
    graph: Graph, diagonal: tuple[int, ...] | None = None
) -> WeightedCertificate:
    """Test |weights|d < 2d. All pure sources share d[0]. No eigenvalue estimate is trusted."""
    s = tuple(int(x) for x in _outward(graph.source).sum(axis=1))
    w = tuple(tuple(int(z) for z in row) for row in _outward(graph.w))
    r = tuple(tuple(int(z) for z in row) for row in _outward(graph.r))
    d = _candidate(s, w, r) if diagonal is None else tuple(diagonal)
    if len(d) != 67 or not all(type(t) is int and t > 0 for t in d):
        raise ValueError("expected 67 strictly positive integers")
    incoming = [0, *(s[j] * d[0] + r[j][0] * d[65] + r[j][1] * d[66] for j in range(64))]
    incoming.extend(sum(v * d[i + 1] for i, v in enumerate(row)) for row in w)
    denoms = [2 * E * z for z in d]
    margins = tuple(b - a for a, b in zip(incoming, denoms, strict=True))
    upper = max(Fraction(a, b) for a, b in zip(incoming, denoms, strict=True))
    return WeightedCertificate(min(margins) > 0, upper, d, margins)


def _sqrt_ceil(value: int) -> int:
    base = isqrt(value)
    return base + int(base * base < value)


def _operator_half(a: Array) -> int:
    """Ceiling of 2^64 ||a/2||₂ by the two principal minors and determinant of a signed Gram."""
    ratios = [float(x).as_integer_ratio() for x in a.ravel()]
    denominator = max(t[1] for t in ratios)
    vals = [num * (denominator // den) for num, den in ratios]
    x, y = vals[::2], vals[1::2]
    xx = sum(v * v for v in x) * D**2
    yy = sum(v * v for v in y) * D**2
    xy = sum(u * v for u, v in zip(x, y, strict=True)) * D**2

    def dominates(t: int) -> bool:
        diag = (2 * denominator * t) ** 2
        return diag >= max(xx, yy) and (diag - xx) * (diag - yy) >= xy * xy

    lo, hi = -1, _sqrt_ceil(xx + yy) // (2 * denominator) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if dominates(mid):
            hi = mid
        else:
            lo = mid
    if not dominates(hi) or (hi and dominates(hi - 1)):
        raise ArithmeticError("invalid spectral interval")
    return hi


def motor_2d_block_certificate(graph: Graph) -> MotorCertificate:
    """Bound the one-step reduced motor map, preserving signs in both Gram matrices."""
    w = Fraction(_operator_half(graph.w.T), D)
    r = Fraction(_operator_half(graph.r), D)
    return MotorCertificate(w * r < 1, w * r, w, r)
