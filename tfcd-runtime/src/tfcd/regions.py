"""Bounded background growth using native 4-64-2 kernels and feed-forward motor links.

Only the neural equilibrium is covered by contraction tests. Standardization, input
projection and the linear classifier live outside the feedback loop. No model code
or file paths can be supplied by a serialized network.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .activity import PROFILES, WIDTH
from .artifacts import fixture
from .certificates import Array, E, Graph, _outward
from .solver import MotorSolver

MAX_REGIONS = 4
MAX_BYTES = 65536
LINK = Fraction(1, 16)
LIMIT = Fraction(66, 100)
HEAD = struct.Struct("<8sBBBB")
Labels = NDArray[np.int64]


def _frozen(value: Array, shape: tuple[int, ...]) -> Array:
    x = np.asarray(value, dtype="<f8")
    if x.shape != shape or not np.all(np.abs(x) <= 1e12):
        raise ValueError("bad coefficient array")
    return np.frombuffer(x.tobytes(), dtype="<f8").reshape(shape)


@lru_cache(maxsize=1)
def _founders() -> Array:
    weights = fixture()[0][:MAX_REGIONS]
    return _frozen(weights, (MAX_REGIONS, 1346))


def kernel(index: int, link: Fraction) -> MotorSolver:
    if (
        type(index) is not int
        or not 0 <= index < MAX_REGIONS
        or not isinstance(link, Fraction)
        or (index == 0 and link)
    ):
        raise ValueError("invalid region")
    if link < 0 or link > 1 or link.denominator & (link.denominator - 1):
        raise ValueError("undocumented coupling")
    x = _founders()[index]
    r = x[384:512].reshape(2, 64).T
    source = x[:256].reshape(4, 64).T
    if link:
        cross = r * float(link)
        if not all(
            Fraction(float(a)) * link == Fraction(float(b))
            for a, b in zip(r.flat, cross.flat, strict=True)
        ):
            raise ValueError("inexact coupling")
        source = np.column_stack((source, cross))
    g = Graph(source, x[256:384].reshape(2, 64), r, x[514:578], x[512:514])
    if max(float(abs(t).max()) for t in (g.source, g.w, g.r)) >= 2:
        raise ValueError("weight envelope")
    solver = MotorSolver(g)
    if solver.motor.c_upper * (1 + link) > LIMIT:
        raise ValueError("coupled motor bound")
    return solver


@dataclass(frozen=True, slots=True)
class Bounds:
    q: Fraction
    c: Fraction
    weights: int
    contacts: int


def certify(network: tuple[MotorSolver, ...], links: tuple[bool, ...]) -> Bounds:
    """Check all full graph rows with positive integer diagonals, including cross contacts."""
    if len(network) != len(links) or len(links) > MAX_REGIONS:
        raise ValueError("dimension mismatch")
    q = c = Fraction(0)
    old = (1, 1)
    weights = contacts = 0
    for i, (s, linked) in enumerate(zip(network, links, strict=True)):
        g = s.graph
        if type(linked) is not bool or (i == 0 and linked) or g.source.shape[1] != (6 if linked else 4):
            raise ValueError("invalid motor link")
        if linked and not np.array_equal(g.source[:, 4:], g.r * float(LINK)):
            raise ValueError("link geometry")
        c = max(c, s.motor.c_upper * (1 + (LINK if linked else Fraction(0))))
        d = s.weighted.diagonal
        # d[0] is the local source weight. Scale this block until all actual
        # incoming diagonals (pure inputs and previous motors) fit under it.
        scale = (max(old if linked else (1,)) + d[0] - 1) // d[0]
        hidden = tuple(n * scale for n in d[1:65])
        motor = (d[65] * scale, d[66] * scale)
        inputs = (1, 1, 1, 1) + (old if linked else ())
        for a, diag, out in (
            (np.column_stack((g.source, g.r)), inputs + motor, hidden),
            (g.w, hidden, motor),
        ):
            for row, denom in zip(_outward(a), out, strict=True):
                num = sum(int(w) * v for w, v in zip(row, diag, strict=True))
                q = max(q, Fraction(num, 2 * E * denom))
            weights += a.size
        contacts += 128 * int(linked)
        old = motor
    if q >= 1 or c > LIMIT:
        raise ValueError("uncertified network")
    return Bounds(q, c, weights, contacts)


class Encoder:
    """One-way dependencies allow a single topological pass over certified local solves."""

    def __init__(
        self,
        mean: Array,
        scale: Array,
        projection: tuple[Array, ...] = (),
        links: tuple[bool, ...] = (),
        founders: tuple[int, ...] | None = None,
    ):
        if (
            len(projection) != len(links)
            or len(links) > MAX_REGIONS
            or any(type(b) is not bool for b in links)
        ):
            raise ValueError("invalid region list")
        self.mean = _frozen(mean, (WIDTH,))
        self.scale = _frozen(scale, (WIDTH,))
        if self.scale.min() < 1e-6 or self.scale[0] != 1 or self.mean[0] != 0:
            raise ValueError("invalid input scaling")
        self.links = tuple(links)
        self.founders = tuple(range(len(links))) if founders is None else tuple(founders)
        if len(self.founders) != len(links) or tuple(sorted(set(self.founders))) != self.founders:
            raise ValueError("noncanonical founder order")
        self.projection = tuple(_frozen(a, (WIDTH, 4)) for a in projection)
        if any(np.max(abs(a)) >= 2 for a in self.projection):
            raise ValueError("invalid projection")
        self.solvers = tuple(
            kernel(i, LINK if link else Fraction(0))
            for i, link in zip(self.founders, self.links, strict=True)
        )
        self.bounds = certify(self.solvers, self.links)

    def normalize(self, x: Array) -> Array:
        if (
            x.ndim != 2
            or x.shape[1] != WIDTH
            or not 1 <= len(x) <= 25000
            or not np.isfinite(x).all()
            or not np.all(x[:, 0] == 1)
        ):
            raise ValueError("invalid feature matrix")
        return np.asarray(np.clip((x - self.mean) / self.scale, -8.0, 8.0), dtype=np.float64)

    def solve(self, x: Array) -> tuple[Array, Array, int]:
        z = self.normalize(x)
        vectors = [z]
        volts: list[Array] = []
        total = 0
        for p, s, linked in zip(self.projection, self.solvers, self.links, strict=True):
            inp = z @ p
            if linked:
                inp = np.column_stack((inp, volts[-1][:, 64:]))
            a = s.solve(inp)
            volts.append(a.voltage)
            vectors.append(a.activation)
            total += int(a.steps.sum())
        return (
            np.column_stack(vectors),
            np.column_stack(volts) if volts else np.empty((len(z), 0)),
            total,
        )


class Readout:
    def __init__(self, profile: str, encoder: Encoder, weights: Array):
        if profile not in PROFILES:
            raise ValueError("unknown placement")
        self.profile = profile
        self.encoder = encoder
        self.weights = _frozen(weights, (WIDTH + 66 * len(encoder.links), 6))

    def scores(self, x: Array) -> Array:
        z = self.encoder.solve(x)[0] @ self.weights
        if not np.isfinite(z).all():
            raise ValueError("nonfinite classifier output")
        return np.asarray(z, dtype=np.float64)

    def pack(self) -> bytes:
        e = self.encoder
        count = len(e.links)
        raw = HEAD.pack(
            b"TFCDREG1",
            tuple(PROFILES).index(self.profile),
            count,
            sum(int(b) << i for i, b in enumerate(e.links)),
            sum(1 << i for i in e.founders),
        )
        raw += b"".join(a.tobytes() for a in (e.mean, e.scale, *e.projection, self.weights))
        if len(raw) + 32 > MAX_BYTES:
            raise ValueError("model quota")
        return raw + hashlib.sha256(raw).digest()

    @classmethod
    def restore(cls, data: bytes, profile: str) -> Readout:
        if (
            not isinstance(data, bytes)
            or not HEAD.size + 32 <= len(data) <= MAX_BYTES
            or hashlib.sha256(data[:-32]).digest() != data[-32:]
        ):
            raise ValueError("bad region record")
        tag, context, n, mask, founders = HEAD.unpack_from(data)
        if (
            tag != b"TFCDREG1"
            or not 0 <= n <= MAX_REGIONS
            or mask >= 1 << n
            or mask & 1
            or context >= len(PROFILES)
            or founders >= 1 << MAX_REGIONS
            or founders.bit_count() != n
            or profile != tuple(PROFILES)[context]
        ):
            raise ValueError("bad region header")
        values = np.frombuffer(data[HEAD.size : -32], dtype="<f8")
        e = Encoder(
            values[:WIDTH],
            values[WIDTH : 2 * WIDTH],
            tuple(values[2 * WIDTH : (2 + 4 * n) * WIDTH].reshape(n, WIDTH, 4)),
            tuple(bool(mask & (1 << i)) for i in range(n)),
            tuple(i for i in range(MAX_REGIONS) if founders & (1 << i)),
        )
        obj = cls(profile, e, values[(2 + 4 * n) * WIDTH :].reshape(-1, 6))
        if obj.pack() != data:
            raise ValueError("noncanonical region model")
        return obj


def _ridge(x: Array, y: Array) -> Array:
    gram = x.T @ x
    penalty = np.full(len(gram), len(x) * 0.001)
    penalty[0] = 0.0
    return np.asarray(np.linalg.solve(gram + np.diag(penalty), x.T @ y), dtype=np.float64)


def _standard(x: Array) -> tuple[Array, Array]:
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-5)
    mean[0], scale[0] = 0, 1
    return mean, scale


def _projection(z: Array, goals: Array, scores: Array) -> Array:
    """Four orthogonal directions in the fitted logit residuals, using fitting rows only."""
    residual = np.exp(5 * (scores - scores.max(axis=1, keepdims=True)))
    residual = goals - residual / residual.sum(axis=1, keepdims=True)
    weights = _ridge(z, residual)
    _, _, v = np.linalg.svd(z @ weights, full_matrices=False)
    p = weights @ v[:4].T
    p = p / np.maximum(1e-4, (z @ p).std(axis=0))
    for j in range(4):
        i = int(np.argmax(abs(p[:, j])))
        if p[i, j] < 0:
            p[:, j] *= -1
    return np.asarray(p / np.maximum(1.0, abs(p).max(axis=0) / 1.9), dtype=np.float64)


def fit(profile: str, encoder: Encoder, x: Array, goals: Array) -> Readout:
    if (
        goals.shape != (len(x), 6)
        or not np.all((goals == 0) | (goals == 1))
        or not np.all(goals.sum(axis=1) == 1)
    ):
        raise ValueError("invalid fitting labels")
    design = encoder.solve(x)[0]
    mu, scale = _standard(design)
    weights = _ridge((design - mu) / scale, goals) / scale[:, None]
    weights[0] -= mu @ weights
    return Readout(profile, encoder, weights)


@dataclass(frozen=True, slots=True)
class Candidate:
    model: Readout
    hits: tuple[int, ...]
    eligible: bool
    round: int


@dataclass(frozen=True, slots=True)
class Generation:
    model: Readout
    history: tuple[Candidate, ...]
    revisions: tuple[bytes, ...]


def _labels(y: Labels, n: int) -> None:
    if y.shape != (n,) or y.dtype.kind not in "iu" or set(y.tolist()) != set(range(6)):
        raise ValueError("all six classes must be present")


def promote(hits: tuple[int, ...], base: tuple[int, ...], totals: tuple[int, ...]) -> bool:
    """Use integer decisions at both acceptance thresholds."""
    if len(totals) != 6 or not all(
        type(n) is int and type(x) is int and type(y) is int and n > 0 and 0 <= x <= n and 0 <= y <= n
        for x, y, n in zip(hits, base, totals, strict=True)
    ):
        raise ValueError("invalid validation counts")
    return (sum(hits) - sum(base)) * 200 >= sum(totals) and all(
        (y - x) * 20 <= n for x, y, n in zip(hits, base, totals, strict=True)
    )


def grow(profile: str, x: Array, y: Labels, xv: Array, yv: Labels) -> Generation:
    """Candidate creation never receives final evaluation rows. Hold out people externally."""
    _labels(y, len(x))
    _labels(yv, len(xv))
    if x.ndim != 2 or x.shape[1] != WIDTH or not 6 <= len(x) <= 25000:
        raise ValueError("training sample cap")
    goals = np.eye(6)[y]
    totals = tuple(map(int, np.bincount(yv, minlength=6)))
    current = fit(profile, Encoder(*_standard(x)), x, goals)
    z = current.encoder.normalize(x)

    def score(model: Readout) -> tuple[int, ...]:
        labels = model.scores(xv).argmax(axis=1)
        return tuple(map(int, np.bincount(yv[labels == yv], minlength=6)))

    anchor = score(current)
    tried = [Candidate(current, anchor, True, 0)]
    revisions = [current.pack()]
    for round_id in range(1, MAX_REGIONS + 1):
        old = current.encoder
        projected = _projection(z, goals, current.scores(x))
        eligible = []
        for linked in (False, True) if old.links else (False,):
            table = Encoder(
                old.mean,
                old.scale,
                (*old.projection, projected),
                (*old.links, linked),
                (*old.founders, round_id - 1),
            )
            candidate = fit(profile, table, x, goals)
            hits = score(candidate)
            ok = promote(hits, anchor, totals)
            tried.append(Candidate(candidate, hits, ok, round_id))
            if ok:
                eligible.append(tried[-1])
        # Re-open the previous state and recheck its behavior before any promotion.
        rollback = Readout.restore(revisions[-1], profile)
        if not np.array_equal(rollback.scores(xv), current.scores(xv)):
            raise RuntimeError("failed rollback")
        if not eligible:
            continue
        best = max(eligible, key=lambda row: (sum(row.hits), -row.model.encoder.bounds.contacts))
        current, anchor = best.model, best.hits
        revisions.append(current.pack())
    return Generation(current, tuple(tried), tuple(revisions))
