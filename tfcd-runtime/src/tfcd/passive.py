"""Streaming three-axis IMU proposal and delayed confirmation. No action interface."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from math import exp, log, sqrt
from pathlib import Path

import numpy as np

from .certificates import Array

LAG = 12
WINDOW = 12
MIN_NEW_INTERVALS = WINDOW - 1 + 2 + LAG


@dataclass(frozen=True, slots=True)
class PassiveRequest:
    proposed: bool
    confirmed: bool
    aroused: bool
    delay_ns: int | None
    observed_31_ns: int | None
    deadline_31_ns: int
    earliest_confirmation_bound_ns: int


def _features(raw: Array, motion: Array) -> tuple[Array, float]:
    x = 0.5 + 0.49 * np.tanh(0.5 * raw)
    vel = np.diff(x, axis=0)
    speed = (vel**2).sum(axis=1)
    accel = (np.diff(vel, axis=0) ** 2).sum(axis=1)
    jerk = (np.diff(vel, n=2, axis=0) ** 2).sum(axis=1)
    prev = np.column_stack([vel[1:-1], vel[:-2], x[2:-1] - 0.5])
    pred = prev @ motion
    residual = ((vel[2:] - pred) ** 2).sum(axis=1)
    corr = (vel[2:] * pred).sum(axis=1) / np.sqrt(1e-9 + speed[2:] * (pred**2).sum(axis=1))
    base = x[4:] - 0.25 * (x[:-4] + x[1:-3] + x[2:-2] + x[3:-1])
    diff = np.stack([((x[k:] - x[:-k]) ** 2).mean(axis=0) for k in (1, 2, 4, 6)])
    a, b, c, d = diff.sum(axis=1)
    relative = np.log((diff[0] + 1e-7) / (diff[2] + 1e-7))
    turn = (vel[1:] * vel[:-1]).sum(axis=1) / np.sqrt(speed[1:] * speed[:-1] + 1e-14)

    def lr(u: float, v: float) -> float:
        return log((u + 1e-7) / (v + 1e-7))

    ca, cj, residual_mean = float(accel.mean()), float(jerk.mean()), float(residual.mean())
    features = np.array(
        [
            lr(a, c),
            lr(a, d),
            lr(b, c),
            lr(b, d),
            lr(ca, a),
            lr(cj, ca),
            lr(residual_mean, float((base**2).sum(axis=1).mean())),
            lr(residual_mean, a),
            lr(float((speed**2).mean()), a * a),
            log(a + 1e-7),
            log(residual_mean + 1e-7),
            corr.mean(),
            relative.mean(),
            relative.std(),
            (relative < 0).mean(),
            (speed > 1e-18).mean(),
            lr(float(speed.max()), a),
            lr(float(accel.max()), ca),
            lr(float(residual.max()), residual_mean),
            lr(float(np.median(speed)), a),
            lr(float(diff[0].max()), a),
            lr(float(diff[0].min()), a),
            turn.mean(),
            (turn**2).mean(),
        ],
        dtype=np.float64,
    )
    return features, sqrt(float(residual[-1]))


class Passive:
    """Consume one raw acceleration in g and one strictly increasing sensor stamp."""

    def __init__(self, path: Path, expected_sha256: str, *, max_gap_ns: int = 150_000_000) -> None:
        shapes = {
            "motion": (9, 3),
            "bound": (),
            "mean": (24,),
            "scale": (24,),
            "centers": (192, 24),
            "bias": (),
            "weights": (192,),
        }
        if type(max_gap_ns) is not int or not 0 < max_gap_ns < 10**10:
            raise ValueError("invalid sensor timing")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha256:
                raise ValueError("IMU calibration mismatch")
            f.seek(0)
            with np.load(f, allow_pickle=False) as values:
                self._fit = {name: np.array(values[name], dtype=np.float64) for name in shapes}
        for name, shape in shapes.items():
            a = self._fit[name]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("invalid IMU coefficients")
        if np.any(self._fit["scale"] <= 0) or self._fit["bound"] <= 0:
            raise ValueError("invalid scale")
        self._retired = False
        self._gap = max_gap_ns
        self._values: deque[Array] = deque(maxlen=WINDOW)
        self._clock: deque[int] = deque(maxlen=32)
        self._pending: deque[tuple[float, int]] = deque([(0.0, 0)] * LAG, maxlen=LAG)
        self._streak = 0
        self._active = 0
        self._charge = 18
        self._age = 0
        self._cool = 0
        self._fast = 0.0
        self._slow = 0.0

    def _arousal(self, value: float) -> bool:
        self._fast = 0.35 * self._fast + 0.65 * value
        self._slow = 0.97 * self._slow + 0.03 * value
        score = self._fast - 0.12 * self._slow
        if self._active == 0:
            if score >= 0.58 and self._charge >= 9 and not self._cool:
                self._active, self._age = 1, 1
                self._charge -= 1
            else:
                self._charge = min(18, self._charge + 1)
                self._cool = max(0, self._cool - 1)
        elif self._active == 1:
            if self._age == 9 or self._charge == 0 or (self._age >= 2 and score < 0.26):
                self._active, self._age = 2, 1
            else:
                self._age += 1
                self._charge -= 1
        elif self._age == 2:
            self._active, self._age, self._cool = 0, 0, 3
        else:
            self._age += 1
        return self._active == 1

    def observe(self, acceleration_g: Array, stamp_ns: int) -> PassiveRequest:
        a = np.asarray(acceleration_g, dtype=np.float64)
        if a.shape != (3,) or not np.isfinite(a).all() or type(stamp_ns) is not int or stamp_ns < 0:
            raise ValueError("one timestamped 3-axis acceleration required")
        if self._retired or (self._clock and not 0 < stamp_ns - self._clock[-1] <= self._gap):
            self._retired = True
            raise ValueError("non-contiguous sensor clock, retire this session")
        self._clock.append(stamp_ns)
        self._values.append(a.copy())
        hit = False
        error = 1.0
        if len(self._values) == WINDOW:
            f = self._fit
            feature, residual = _features(np.stack(self._values), f["motion"])
            error = min(1.0, residual / float(f["bound"]))
            if feature[15] >= 0.8:
                z = np.clip((feature - f["mean"]) / f["scale"], -6.0, 6.0)
                projection = np.exp(-np.sum((z - f["centers"]) ** 2, axis=1) / 16.0)
                logit = float(f["bias"] + projection @ f["weights"])
                hit = 1 / (1 + exp(-max(-700.0, logit))) >= 0.85
        self._streak = min(3, self._streak + 1) if hit else 0
        pending, then = self._pending.popleft()
        self._pending.append(((1 + 0.2 * error) if self._streak == 3 else 0.0, stamp_ns))
        confirmed = pending > 0 and hit
        awake = self._arousal(pending if confirmed else 0.0)
        return PassiveRequest(
            self._streak == 3,
            confirmed,
            awake,
            stamp_ns - then if confirmed else None,
            stamp_ns - self._clock[0] if len(self._clock) == 32 else None,
            31 * self._gap,
            MIN_NEW_INTERVALS * self._gap,
        )
