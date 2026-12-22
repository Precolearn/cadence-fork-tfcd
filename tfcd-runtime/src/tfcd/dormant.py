"""Background topology selection with a fixed 64-slot budget per pair of motor outputs.

A prepared slot programs a sparse offer and a rank-one direction. Its second latch
remains zero until activation. Candidates never mutate a running foreground actor.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Final

import numpy as np
from numpy.typing import NDArray

from .activity import WIDTH
from .certificates import Array, Graph
from .regions import _frozen, _ridge, _standard
from .solver import MotorSolver

LIMIT: Final = 64
GRID: Final = (4, 8, 16, 32, 64)
PROFILES: Final = ("waist", "pocket", "watch", "watch-time")
COUNTS: Final = (6, 6, 18, 18)
HEAD = struct.Struct("<4sBBB")
MAX_ROWS = 25000
MAX_FILE = 65536
Ints = NDArray[np.int64]


def groups(profile: str) -> int:
    return COUNTS[PROFILES.index(profile)]


def _data(x: Array) -> Array:
    x = np.asarray(x, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or not 1 <= len(x) <= MAX_ROWS
        or not np.all(x[:, 0] == 1)
        or not np.all(np.abs(x) < 1e6)
    ):
        raise ValueError("invalid sensor features")
    return x


def _labels(y: Ints, count: int, classes: int) -> None:
    if y.shape != (count,) or y.dtype.kind not in "iu" or set(y.tolist()) != set(range(classes)):
        raise ValueError("every class must be represented")


def _factors(w: Array) -> tuple[Array, Array]:
    """Store a unit-scale direction and a dyadic amplitude for each output pair and contact."""
    pairs = w.reshape(-1, 2, LIMIT)
    scale = np.max(abs(pairs), axis=1)
    power = np.where(scale > 0, np.ldexp(np.ones_like(scale), np.frexp(scale)[1]), 0.0)
    p = pairs / np.where(power == 0, 1, power)[:, None, :]
    if not np.array_equal(power[:, None, :] * p, pairs):
        raise ArithmeticError("inexact rank-one decomposition")
    return p.reshape(w.shape), power


def _gain(directions: Array, amplitudes: Array, programmed: int, engaged: int) -> Array:
    # (a,b) = (0,0) when unused, (1,0) if prepared, (1,stored amplitude) when engaged.
    a = np.arange(LIMIT) < programmed
    b = amplitudes * (np.arange(LIMIT) < engaged)
    return np.asarray(
        (directions.reshape(-1, 2, LIMIT) * (a * b)[:, None, :]).reshape(directions.shape),
        dtype=np.float64,
    )


def cost(pair: Array) -> Fraction:
    """Squared Frobenius norm treating each stored coefficient as an exact dyadic."""
    return sum((Fraction(float(v)) ** 2 for v in pair.flat), start=Fraction())


def _solvers(routes: Array, columns: Array, *, feedback: bool = True) -> tuple[MotorSolver, ...]:
    slope = routes.copy()
    slope[:, 0] = 0.0
    source = np.column_stack((slope, -slope))
    items = []
    for pair in columns.reshape(-1, 2, LIMIT):
        if cost(pair) > 9:
            raise ValueError("exhausted contraction budget")
        back = pair.T * 0.25 if feedback else np.zeros((LIMIT, 2))
        if feedback and not np.array_equal(back.T * 4, pair):
            raise ValueError("inexact return connection")
        g = Graph(source, pair, back, routes[:, 0], np.zeros(2))
        items.append(MotorSolver(g))
    return tuple(items)


def _potential(solvers: tuple[MotorSolver, ...], z: Array) -> Array:
    raw = np.column_stack((z, -z))
    return np.column_stack([s.solve(raw).voltage[:, -2:] for s in solvers])


@dataclass(frozen=True, eq=False)
class Circuit:
    profile: str
    mean: Array
    scale: Array
    linear: Array
    slots: int
    routes: Array
    columns: Array

    def __post_init__(self) -> None:
        k = groups(self.profile)
        if type(self.slots) is not int or not 0 <= self.slots <= LIMIT:
            raise ValueError("slot budget")
        for name, shape in (
            ("mean", (WIDTH,)),
            ("scale", (WIDTH,)),
            ("linear", (WIDTH, k)),
            ("routes", (LIMIT, WIDTH)),
            ("columns", (k, LIMIT)),
        ):
            object.__setattr__(self, name, _frozen(getattr(self, name), shape))
        if self.mean[0] != 0 or self.scale[0] != 1 or np.any(self.scale < 1e-5):
            raise ValueError("invalid normalization")
        if np.any(self.routes[self.slots :]) or np.any(self.columns[:, self.slots :]):
            raise ValueError("unallocated slot in use")
        if (
            not np.isin(self.routes[:, 0], (-0.5, 0, 0.5)).all()
            or not np.isin(self.routes[:, 1:], (-1.5, 0, 1.5)).all()
            or not np.isin(np.count_nonzero(self.routes[: self.slots, 1:], axis=1), (1, 2, 4)).all()
            or np.max(abs(self.columns)) >= 2
        ):
            raise ValueError("bad sensor path or coefficient")
        if self.slots:
            _ = self.solvers

    @cached_property
    def solvers(self) -> tuple[MotorSolver, ...]:
        p, b = _factors(self.columns)
        return _solvers(self.routes, _gain(p, b, self.slots, self.slots))

    def normalize(self, x: Array) -> Array:
        return np.asarray(np.clip((_data(x) - self.mean) / self.scale, -8.0, 8.0), dtype=np.float64)

    def scores(self, x: Array, *, feedback: bool = True) -> Array:
        z = self.normalize(x)
        readout = np.asarray(z @ self.linear, dtype=np.float64)
        if self.slots:
            solvers = self.solvers if feedback else _solvers(self.routes, self.columns, feedback=False)
            readout += _potential(solvers, z)
        return readout

    def check_preparation(self, child: Circuit, x: Array) -> None:
        """Programming directions may change unused hidden activations, never a motor output."""
        if (
            not isinstance(child, Circuit)
            or self.profile != child.profile
            or self.slots >= child.slots
            or not np.array_equal(self.routes[: self.slots], child.routes[: self.slots])
            or not np.array_equal(self.mean, child.mean)
            or not np.array_equal(self.scale, child.scale)
        ):
            raise ValueError("not an extension")
        w = child.columns.copy()
        w[:, : self.slots] = self.columns[:, : self.slots]
        p, b = _factors(w)
        staged = _gain(p, b, child.slots, self.slots)
        if not np.array_equal(staged, self.columns):
            raise ArithmeticError("changed weight")
        z = self.normalize(x)
        before = _potential(self.solvers, z)
        after = _potential(_solvers(child.routes, staged), z)
        if before.tobytes() != after.tobytes():
            raise ArithmeticError("preparation changed motor output")

    def pack(self) -> bytes:
        raw = HEAD.pack(b"DL01", PROFILES.index(self.profile), groups(self.profile), self.slots)
        raw += (2 * self.routes).astype("i1").tobytes()
        for a in (self.mean, self.scale, self.linear, self.columns):
            raw += a.astype("<f8", copy=False).tobytes()
        if len(raw) + 32 > MAX_FILE:
            raise ValueError("program too large")
        return hashlib.sha256(raw).digest() + raw

    @classmethod
    def restore(cls, payload: bytes, profile: str) -> Circuit:
        k = groups(profile)
        size = 32 + HEAD.size + WIDTH * LIMIT + 8 * ((2 + k) * WIDTH + k * LIMIT)
        if (
            not isinstance(payload, bytes)
            or len(payload) != size
            or size > MAX_FILE
            or hashlib.sha256(payload[32:]).digest() != payload[:32]
        ):
            raise ValueError("corrupt circuit")
        tag, index, n, slots = HEAD.unpack_from(payload, 32)
        if tag != b"DL01" or PROFILES.index(profile) != index or n != k or slots > LIMIT:
            raise ValueError("wrong circuit profile")
        pos = 32 + HEAD.size
        paths = (
            np.frombuffer(payload, dtype="i1", offset=pos, count=WIDTH * LIMIT).reshape(LIMIT, WIDTH)
            * 0.5
        )
        pos += WIDTH * LIMIT
        nums = np.frombuffer(payload, dtype="<f8", offset=pos)
        a, b = WIDTH * 2, WIDTH * (k + 2)
        fresh = cls(
            profile,
            nums[:WIDTH],
            nums[WIDTH:a],
            nums[a:b].reshape(WIDTH, k),
            slots,
            paths,
            nums[b:].reshape(k, LIMIT),
        )
        if fresh.pack() != payload:
            raise ValueError("noncanonical circuit")
        return fresh


def offers() -> Array:
    """Fixed dictionary of single axes and sparse hyperplanes, independent of labels and sensors."""
    rng = np.random.default_rng(70264)
    paths = []
    for k in range(1, WIDTH):
        for shift in (0.0, -0.5):
            for side in (-1.5, 1.5):
                col = np.zeros(WIDTH)
                col[0] = shift
                col[k] = side
                paths.append(col)
    for count in (2, 4):
        for _ in range(256):
            col = np.zeros(WIDTH)
            col[0] = rng.choice([-0.5, 0.0, 0.5])
            ids = rng.choice(WIDTH - 1, size=count, replace=False) + 1
            col[ids] = rng.choice([-1.5, 1.5], size=count)
            paths.append(col)
    return np.stack(paths)


def design(z: Array, paths: Array) -> Array:
    # phi(x)-phi(-x) is exactly 1.1*tanh(x/2) in the real-valued model.
    h = 1.1 * np.tanh(z[:, 1:] * 0.5) @ paths[:, 1:].T + paths[:, 0]
    return np.asarray(np.tanh(0.5 * h) * np.where(h < 0, 0.1, 1.0), dtype=np.float64)


def order(z: Array, hidden: Array, target: Array) -> Ints:
    """Exact incremental reduction in the penalized least-squares criterion in real arithmetic."""
    gram = z.T @ z
    gram += np.diag([0.0] + [len(z) * 0.001] * (len(gram) - 1))
    ab = z.T @ hidden
    bb = hidden.T @ hidden
    bb.flat[:: 1 + len(bb)] += len(z) * 0.001
    initial = np.linalg.solve(gram, ab)
    bb -= ab.T @ initial
    by = hidden.T @ target - initial.T @ (z.T @ target)
    ids = []
    for _ in range(LIMIT):
        d = bb.diagonal()
        valid = d > 1e-10
        scores = np.sum(by**2, axis=1) / np.where(valid, d, 1)
        i = int(np.argmax(np.where(valid, scores, -np.inf)))
        if not valid[i] or not np.isfinite(scores[i]):
            raise ArithmeticError("singular feature allocation")
        ids.append(i)
        column = bb[:, i].copy()
        step = column / d[i]
        by -= step[:, None] * by[i]
        bb -= step[:, None] * column
        bb[i, :] = 0
        bb[:, i] = 0
    return np.array(ids, dtype=np.int64)


def permitted(new: tuple[int, ...], old: tuple[int, ...], support: tuple[int, ...]) -> bool:
    if len(new) != len(old) or len(old) != len(support) or not support:
        raise ValueError("missing class results")
    if not all(
        type(t) is int and type(a) is int and type(b) is int and 0 <= a <= t and 0 <= b <= t and t > 0
        for a, b, t in zip(new, old, support, strict=True)
    ):
        raise ValueError("invalid class counts")
    return (sum(new) - sum(old)) * 200 >= sum(support) and all(
        (a - b) * 20 >= -t for a, b, t in zip(new, old, support, strict=True)
    )


@dataclass(frozen=True, slots=True)
class Entry:
    model: Circuit
    hits: tuple[int, ...]
    eligible: bool


@dataclass(frozen=True, slots=True)
class Allocation:
    base: Entry
    entries: tuple[Entry, ...]
    support: tuple[int, ...]

    @property
    def selected(self) -> Entry:
        return max(
            (row for row in self.entries if row.eligible),
            key=lambda row: (sum(row.hits), -row.model.slots),
            default=self.base,
        )


def fit_candidate(
    base: Circuit, z: Array, goals: Array, paths: Array, hidden: Array, indices: Ints
) -> Circuit:
    n = len(indices)
    routes = np.zeros((LIMIT, WIDTH))
    routes[:n] = paths[indices]
    w = np.zeros((goals.shape[1], LIMIT))
    w[:, :n] = _ridge(np.column_stack((z, hidden[:, indices])), goals)[WIDTH:].T
    for pair in w.reshape(-1, 2, LIMIT):
        pair /= max(1.0, float(np.linalg.norm(pair)) / 2.95, float(np.max(np.abs(pair))) / 1.95)
    provisional = Circuit(base.profile, base.mean, base.scale, base.linear, n, routes, w)
    motor = _potential(provisional.solvers, z)
    head = _ridge(z, goals - motor)
    return Circuit(base.profile, base.mean, base.scale, head, n, routes, w)


def allocate(
    profile: str, x: Array, y: Ints, validation: Array, labels: Ints, *, shuffled: bool = False
) -> Allocation:
    k = groups(profile)
    x, validation = _data(x), _data(validation)
    _labels(y, len(x), k)
    _labels(labels, len(validation), k)
    goals = np.eye(k)[y]
    mean, scale = _standard(x)
    z = np.clip((x - mean) / scale, -8.0, 8.0)
    base = Circuit(
        profile, mean, scale, _ridge(z, goals), 0, np.zeros((LIMIT, WIDTH)), np.zeros((k, LIMIT))
    )
    paths = offers()
    hidden = design(z, paths)
    seq = (
        np.random.default_rng(70265).permutation(len(paths))[:LIMIT]
        if shuffled
        else order(z, hidden, goals)
    )
    totals = tuple(map(int, np.bincount(labels.astype(np.int64), minlength=k)))

    def score(model: Circuit) -> tuple[int, ...]:
        mask = model.scores(validation).argmax(axis=1) == labels
        return tuple(map(int, np.bincount(labels[mask].astype(np.int64), minlength=k)))

    previous = base
    initial = score(base)
    candidates = []
    for n in GRID:
        candidate = fit_candidate(base, z, goals, paths, hidden, seq[:n])
        previous.check_preparation(candidate, validation[:128])
        hits = score(candidate)
        candidates.append(Entry(candidate, hits, permitted(hits, initial, totals)))
        previous = candidate
    return Allocation(Entry(base, initial, True), tuple(candidates), totals)
