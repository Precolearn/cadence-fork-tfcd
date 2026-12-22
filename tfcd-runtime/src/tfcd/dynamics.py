"""Small causal predictors. State labels and device names are absent from the learning interface."""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass

import numpy as np

from .certificates import Array

HISTORY = 17
HORIZONS = (1, 8, 16, 64)
ORDERS = {"hold": 0, "output": 7, "paired": 16, "interaction": 24, "plan": 29}
RIDGES = (1e-8, 1e-5, 1e-2, 1.0)
HEADER = struct.Struct("<4sBBQddd")
MAX_SIGNAL = 1.0e6


def _valid(data: Array) -> bool:
    return bool(np.isfinite(data).all() and (np.abs(data) <= MAX_SIGNAL).all())


def _tape(data: Array, n: int = HISTORY) -> Array:
    pair = np.asarray(data, dtype=np.float64)
    if pair.ndim != 2 or pair.shape[1] != 2 or len(pair) < n or not _valid(pair):
        raise ValueError("finite (input, observation) pairs required")
    return pair


def _features(past: Array, plan: Array | None, width: int) -> Array:
    """Rows are batches. The last column in each history is the issue time."""
    y = past[:, :, 1]
    u = past[:, :, 0]
    level = y[:, -1]
    force = u[:, -1]
    change = level - y[:, -9]
    parts = [
        level,
        *(level - y[:, -1 - d] for d in (1, 2, 4, 8, 16)),
        y[:, -4:].mean(1) - y[:, -8:-4].mean(1),
    ]
    if width > 7:
        parts.extend(
            [
                force,
                *(force - u[:, -1 - d] for d in (1, 2, 4, 8, 16)),
                u[:, -4:].mean(1),
                u[:, -8:].mean(1),
                u[:, -16:].mean(1),
            ]
        )
    if width > 16:
        parts.extend(
            [
                level * level,
                force * force,
                level * force,
                np.abs(force),
                change * np.abs(change),
                np.sign(change),
                change * force,
                np.abs(level - y[:, -2]),
            ]
        )
    if width > 24:
        if plan is None or not np.array_equal(force, plan[:, 0]):
            raise ValueError("plan must start with the known current input")
        weights = np.arange(plan.shape[1], 0, -1, dtype=np.float64)
        parts.extend(
            [
                plan.mean(1),
                plan @ (weights / weights.sum()),
                plan[:, -1],
                np.abs(plan).mean(1),
                (plan * plan).mean(1),
            ]
        )
    return np.column_stack(parts)[:, :width]


def windows(data: Array, h: int, *, start: int = HISTORY - 1) -> tuple[Array, Array, Array]:
    """All complete, consecutive histories, candidate inputs and targets. No padding."""
    if type(h) is not int or h not in HORIZONS or type(start) is not int or start < HISTORY - 1:
        raise ValueError("unsupported horizon or history")
    a = _tape(data, start + h + 1)
    past = np.lib.stride_tricks.sliding_window_view(a, HISTORY, axis=0)
    plan = np.lib.stride_tricks.sliding_window_view(a[:, 0], h)
    return past[start - HISTORY + 1 : -h].swapaxes(1, 2), plan[start:-1], a[start + h :, 1]


@dataclass(frozen=True, slots=True, eq=False)
class Predictor:
    horizon: int
    kind: str
    count: int
    bias: float
    ridge: float
    scale: float
    weights: Array

    def __post_init__(self) -> None:
        a = np.asarray(self.weights, dtype="<f8")
        if (
            type(self.horizon) is not int
            or self.horizon not in HORIZONS
            or self.kind not in ORDERS
            or (self.horizon == 1 and self.kind == "plan")
            or type(self.count) is not int
            or not 0 < self.count < 2**48
            or self.ridge not in RIDGES
            or not math.isfinite(self.bias)
            or not math.isfinite(self.scale)
            or not 0 <= self.scale <= 2 * MAX_SIGNAL
            or a.shape != (ORDERS[self.kind],)
            or not np.isfinite(a).all()
            or (not a.size and (self.bias != 0 or self.ridge != RIDGES[0]))
        ):
            raise ValueError("invalid predictor")
        object.__setattr__(self, "weights", np.frombuffer(a.tobytes(), dtype="<f8"))

    def predict(self, past: Array, plan: Array | None = None) -> Array:
        """No future response parameter. Supply a plan only for a model that uses it."""
        rows = np.asarray(past, dtype=np.float64)
        if rows.ndim != 3 or rows.shape[1:] != (HISTORY, 2) or not len(rows) or not _valid(rows):
            raise ValueError("17 sample histories required")
        if (plan is None) != (self.kind != "plan"):
            raise ValueError("wrong information boundary")
        if plan is not None:
            plan = np.asarray(plan, dtype=np.float64)
            if plan.shape != (len(rows), self.horizon) or not _valid(plan):
                raise ValueError("finite input plans required")
        if not self.weights.size:
            return rows[:, -1, 1].copy()
        predicted = rows[:, -1, 1] + self.bias + _features(rows, plan, len(self.weights)) @ self.weights
        if not np.isfinite(predicted).all():
            raise ArithmeticError("nonfinite forecast")
        return predicted

    def pack(self) -> bytes:
        return (
            HEADER.pack(
                b"DY01", self.horizon, len(self.weights), self.count, self.bias, self.ridge, self.scale
            )
            + self.weights.tobytes()
        )

    @classmethod
    def unpack(cls, raw: bytes) -> Predictor:
        if len(raw) < HEADER.size:
            raise ValueError("incomplete predictor")
        v, h, k, n, b, r, s = HEADER.unpack_from(raw)
        names = {m: kind for kind, m in ORDERS.items()}
        if v != b"DY01" or k not in names or len(raw) != HEADER.size + 8 * k:
            raise ValueError("unknown predictor or length")
        return cls(h, names[k], n, b, r, s, np.frombuffer(raw[HEADER.size :], dtype="<f8"))


class Statistics:
    """Centred sufficient statistics. Combining chunks never requires old raw frames."""

    def __init__(self, h: int):
        if type(h) is not int or h not in HORIZONS:
            raise ValueError("unsupported horizon")
        self.horizon = h
        self.width = 24 if h == 1 else 29
        self.mean = np.zeros(self.width + 1)
        self.scatter = np.zeros((self.width + 1, self.width + 1))
        self.count = 0

    def record(self, past: Array, inputs: Array, target: Array) -> None:
        if (
            past.ndim != 3
            or past.shape[1:] != (HISTORY, 2)
            or not len(past)
            or target.shape != (len(past),)
            or inputs.shape != (len(past), self.horizon)
            or not all(_valid(v) for v in (past, inputs, target))
            or not np.array_equal(past[:, -1, 0], inputs[:, 0])
            or self.count + len(past) >= 2**48
        ):
            raise ValueError("invalid completed transitions")
        x = _features(past, inputs, self.width)
        t = np.column_stack([x, target - past[:, -1, 1]])
        mean = t.mean(axis=0)
        t -= mean
        delta = mean - self.mean
        n = len(past)
        weight = n / (self.count + n)
        self.scatter += t.T @ t + self.count * weight * np.outer(delta, delta)
        self.mean += weight * delta
        self.count += n

    def fit(self, kind: str, ridge: float = RIDGES[0]) -> Predictor:
        if self.count < 32 or kind not in ORDERS or (k := ORDERS[kind]) > self.width:
            raise ValueError("incomplete fit or unknown order")
        if ridge not in RIDGES or (kind == "hold" and ridge != RIDGES[0]):
            raise ValueError("unsupported shrinkage")
        cov = self.scatter / self.count
        s = math.sqrt(float(cov[-1, -1]))
        if not k:
            return Predictor(self.horizon, kind, self.count, 0.0, ridge, s, np.empty(0))
        scale = np.sqrt(np.diag(cov)[:k])
        scale[scale < 1e-12] = 1.0
        matrix = cov[:k, :k] / np.outer(scale, scale)
        weights = np.linalg.solve(matrix + ridge * np.eye(k), cov[:k, -1] / scale) / scale
        intercept = float(self.mean[-1] - self.mean[:k] @ weights)
        return Predictor(self.horizon, kind, self.count, intercept, ridge, s, weights)


class Stream:
    """An observation settles exactly one old prediction, only when its horizon has elapsed."""

    def __init__(self, h: int):
        self.stats = Statistics(h)
        self._frames: deque[tuple[float, float]] = deque(maxlen=HISTORY + h)

    def append(self, u: float, y: float) -> bool:
        if not all(math.isfinite(v) and abs(v) <= MAX_SIGNAL for v in (u, y)):
            raise ValueError("bad sample")
        self._frames.append((float(u), float(y)))
        if len(self._frames) != self._frames.maxlen:
            return False
        self.stats.record(*windows(np.asarray(self._frames), self.stats.horizon))
        return True

    def predict(self, model: Predictor, plan: Array | None = None) -> float:
        if self.stats.horizon != model.horizon or len(self._frames) < HISTORY:
            raise ValueError("incompatible stream")
        a = np.asarray(self._frames)[-HISTORY:]
        u = None if plan is None else np.asarray(plan)[None, :]
        return float(model.predict(a[None, ...], u)[0])


@dataclass(frozen=True, slots=True)
class Selection:
    prefix: int
    validation: int
    scores: dict[str, tuple[float, float]]
    models: dict[str, Predictor]


def learn(data: Array, h: int) -> Selection:
    """A chronological shadow trial of increasingly rich alternatives. Returns frozen predictors."""
    pairs = _tape(data)
    cut = 3 * len(pairs) // 4
    stats = Statistics(h)
    stats.record(*windows(pairs[:cut], h))
    past, inputs, target = windows(pairs, h, start=cut - 1)
    trials: dict[str, tuple[float, float]] = {}
    for kind, width in ORDERS.items():
        if width > stats.width:
            break
        choices = []
        for ridge in RIDGES if width else RIDGES[:1]:
            p = stats.fit(kind, ridge)
            pred = p.predict(past, inputs if kind == "plan" else None)
            error = float(np.mean((pred - target) ** 2))
            if not math.isfinite(error):
                raise ArithmeticError("nonfinite calibration")
            choices.append((error, ridge))
        trials[kind] = min(choices)
    available = [name for name in trials if name != "plan"]
    orders = {
        "output": "output",
        "live": min(available, key=lambda n: trials[n][0]),
        "given": min(trials, key=lambda n: trials[n][0]),
    }
    first = stats.count
    stats.record(*windows(pairs, h, start=cut - h))
    models = {label: stats.fit(kind, trials[kind][1]) for label, kind in orders.items()}
    return Selection(first, len(past), trials, models)


def rollout(model: Predictor, initial: Array, future: Array, limits: tuple[float, float]) -> Array:
    """Only the input column may continue after initialisation. Return the full run or a short prefix."""
    if model.horizon != 1:
        raise ValueError("recursive forecast needs a one-step model")
    frame = _tape(initial)[-HISTORY:].copy()
    lo, hi = limits
    if not -MAX_SIGNAL <= lo < hi <= MAX_SIGNAL:
        raise ValueError("invalid domain")
    u = np.asarray(future, dtype=np.float64)
    if u.ndim != 1 or not _valid(u):
        raise ValueError("bad input sequence")
    result = []
    for next_u in u:
        try:
            y = float(model.predict(frame[None, :, :])[0])
        except ArithmeticError:
            break
        if not lo <= y <= hi:
            break
        result.append(y)
        frame[:-1] = frame[1:]
        frame[-1] = next_u, y
    return np.asarray(result, dtype=np.float64)
