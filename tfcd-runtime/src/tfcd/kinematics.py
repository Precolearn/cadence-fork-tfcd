"""Causal affine motion prediction. Language embeddings are outside this control path."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .certificates import Array


def _matrix(value: Array) -> Array:
    data = np.asarray(value, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all() or len(data) == 0:
        raise ValueError("expected one or more finite xy pairs")
    return data


def history(position: Array, command: Array, lengths: Sequence[int]) -> tuple[Array, Array]:
    """At the first frame of every episode the velocity and previous command are zero."""
    pos = _matrix(position)
    action = _matrix(command)
    if (
        len(action) != len(pos)
        or len(lengths) == 0
        or any(type(i) is not int or i < 1 for i in lengths)
        or sum(lengths) != len(pos)
    ):
        raise ValueError("inconsistent trajectories")
    ends = np.cumsum(lengths, dtype=np.int64)
    cuts = np.r_[0, ends[:-1]]
    velocity = np.zeros_like(pos)
    previous = np.zeros_like(action)
    velocity[1:] = np.diff(pos, axis=0)
    previous[1:] = action[:-1]
    velocity[cuts] = previous[cuts] = 0
    return velocity, previous


@dataclass(frozen=True, slots=True, eq=False)
class AffineMotion:
    coefficients: Array

    def __post_init__(self) -> None:
        a = np.asarray(self.coefficients, dtype=np.float64)
        if a.shape != (6, 2) or not np.isfinite(a).all():
            raise ValueError("a 6 x 2 affine velocity map is required")
        object.__setattr__(
            self, "coefficients", np.frombuffer(a.tobytes(), dtype=np.float64).reshape(6, 2)
        )

    @classmethod
    def fit(cls, positions: Array, commands: Array, lengths: Sequence[int]) -> AffineMotion:
        pos = _matrix(positions)
        action = _matrix(commands)
        velocity, last = history(pos, action, lengths)
        start = np.setdiff1d(np.arange(len(pos)), np.cumsum(lengths) - 1)
        if len(start) < 6:
            raise ValueError("insufficient training transitions")
        x = np.c_[action, velocity, last][start]
        y = pos[start + 1] - pos[start]
        scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 1e-8)
        v = x / scale
        solution = np.linalg.solve(v.T @ v + 1e-5 * np.eye(6), v.T @ y)
        return cls(solution / scale[:, None])

    def predict(
        self, position: Array, velocity: Array, previous: Array, commands: Sequence[Array]
    ) -> Array:
        """Roll out the supplied command plan. There is no future observation argument."""
        p, v, a = (_matrix(x) for x in (position, velocity, previous))
        if p.shape != v.shape or p.shape != a.shape or len(commands) == 0:
            raise ValueError("inconsistent motion inputs")
        p = p.copy()
        for q in commands:
            u = _matrix(q)
            if u.shape != p.shape:
                raise ValueError("one command required per trajectory")
            v = np.c_[u, v, a] @ self.coefficients
            p += v
            a = u
        if not np.isfinite(p).all():
            raise ArithmeticError("nonfinite rollout")
        return p
