# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Project 89
# Adapted from project-89/platonic-manifolds 5fdfa76 (zero_nn/fiber_bundle_lm.py
# and procrustes_gauge.py). Changes include typed validation, fixed two-slot binding
# and an offline bijective assignment. See licenses/Apache-2.0.txt.
"""Frozen, discrete relation vocabulary. These operators never consume motor positions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .certificates import Array


def unit(x: Array) -> Array:
    a = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("undefined semantic direction")
    return np.asarray(a / norms, dtype=np.float64)


def freeze(x: Array) -> Array:
    return np.frombuffer(np.asarray(x, dtype="<f8").tobytes(), dtype="<f8").reshape(x.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Vocabulary:
    vectors: Array
    weights: Array

    @classmethod
    def centered(cls, vectors: Array, counts: Array, *, eos: int, sif: float = 1e-3) -> Vocabulary:
        """Unigram center, preserving inactive rows. Weight only from the atlas training split."""
        x = np.asarray(vectors, dtype=np.float64)
        mass = np.array(counts, dtype=np.float64, copy=True)
        if x.ndim != 2 or x.shape[1] == 0 or mass.shape != (len(x),) or not 0 <= eos < len(x):
            raise ValueError("incompatible vocabulary")
        mass[eos] = 0
        if (
            not np.isfinite(x).all()
            or not np.isfinite(mass.sum())
            or np.any(mass < 0)
            or mass.sum() <= 0
            or not 0 < sif < np.inf
        ):
            raise ValueError("invalid training data")
        p = mass / mass.sum()
        active = np.linalg.norm(x, axis=1) > 1e-12
        delta = x - (p @ x)
        length = np.linalg.norm(delta, axis=1)
        keep = active & (length > 1e-12)
        delta[~keep] = 0
        delta[keep] /= length[keep, None]
        return cls(freeze(delta), freeze(sif / (sif + p)))

    def pool(self, ids: Sequence[int]) -> Array:
        if not ids or min(ids) < 0 or max(ids) >= len(self.vectors):
            raise ValueError("empty or unknown lexical item")
        ix = np.asarray(ids)
        if not np.issubdtype(ix.dtype, np.integer):
            raise ValueError("token ids required")
        return unit((self.weights[ix, None] * self.vectors[ix]).sum(axis=0))


def bind(first: Array, second: Array) -> Array:
    """Direct sum of two orthogonal slots. Order matters."""
    if first.shape != second.shape or first.ndim not in (1, 2) or not first.size:
        raise ValueError("incompatible slots")
    return np.asarray(
        np.concatenate((unit(first), unit(second)), axis=-1) / np.sqrt(2.0), dtype=np.float64
    )


def orthogonal(moment: Array) -> Array:
    if moment.ndim != 2 or moment.shape[0] != moment.shape[1] or not moment.size:
        raise ValueError("expected a square cross moment")
    if not np.isfinite(moment).all():
        raise ValueError("invalid moment")
    left, _, right = np.linalg.svd(moment, full_matrices=False)
    return np.asarray(left @ right, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class Gauge:
    origin_x: Array
    origin_y: Array
    rotation: Array

    @classmethod
    def fit(cls, x: Array, y: Array, *, identity_prior: float = 1.0) -> Gauge:
        if x.ndim != 2 or x.shape != y.shape or len(x) < 2 or not 0 <= identity_prior < np.inf:
            raise ValueError("invalid calibration")
        a, b = x.mean(axis=0), y.mean(axis=0)
        cross = unit(x - a).T @ unit(y - b)
        r = orthogonal(cross + identity_prior * (len(x) / x.shape[1]) * np.eye(x.shape[1]))
        return cls(freeze(a), freeze(b), freeze(r))

    def query(self, x: Array) -> Array:
        return unit((x - self.origin_x) @ self.rotation)

    def target(self, y: Array) -> Array:
        return unit(y - self.origin_y)


def assignment(similarity: Array) -> NDArray[np.int64]:
    """Dense Hungarian assignment. Column order must be randomized externally for blind tests."""
    score = np.asarray(similarity, dtype=np.float64)
    n = len(score)
    if score.shape != (n, n) or n == 0 or not np.isfinite(score).all() or np.max(np.abs(score)) > 1e10:
        raise ValueError("a finite square score matrix is required")
    p = np.zeros(n + 1, dtype=np.int64)
    prev = np.zeros_like(p)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j = 0
        distance = np.full(n + 1, np.inf)
        seen = np.zeros(n + 1, dtype=bool)
        while p[j] != 0:
            seen[j] = True
            row = p[j]
            free = np.flatnonzero(~seen)
            slack = -score[row - 1, free - 1] - u[row] - v[free]
            improve = slack < distance[free]
            distance[free[improve]] = slack[improve]
            prev[free[improve]] = j
            j = int(free[np.argmin(distance[free])])
            amount = distance[j]
            u[p[seen]] += amount
            v[seen] -= amount
            distance[free] -= amount
        while j:
            p[j] = p[prev[j]]
            j = int(prev[j])
    columns = np.zeros(n, dtype=np.int64)
    columns[p[1:] - 1] = np.arange(n)
    return columns
