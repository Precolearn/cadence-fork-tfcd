"""Read-only ATLAS ABI v2 L256 data and a bounded S2 centroid bank."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from .certificates import Array
from .roles import unit

_FIELDS = {
    "ep_keys": "<f4",
    "ep_len": "<i8",
    "ep_sig_ids": "<i4",
    "ep_sig_w": "<f4",
    "ep_tokens": "<u2",
    "ep_domain_ids": "u1",
    "ep_trust_c": "<f4",
}


def _frozen(x: NDArray[Any]) -> NDArray[Any]:
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Episodes:
    keys: NDArray[np.float32]
    ids: NDArray[np.int32]
    weights: NDArray[np.float32]
    tokens: NDArray[np.uint16]
    domains: NDArray[np.uint8]
    trust: NDArray[np.float32]

    @classmethod
    def read(cls, source: Path, expected_sha256: str) -> Episodes:
        """The expected digest must come from a trusted, independent manifest."""
        if not source.is_file() or source.stat().st_size > 2**30:
            raise ValueError("invalid cartridge size")
        with source.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected_sha256:
                raise ValueError("cartridge digest mismatch")
            file.seek(0)
            try:
                with ZipFile(file) as zipped:
                    records = zipped.infolist()
                    if (
                        len(records) != len(_FIELDS)
                        or {item.filename for item in records} != {f"{k}.npy" for k in _FIELDS}
                        or sum(item.file_size for item in records) > 2**30
                    ):
                        raise ValueError("unexpected cartridge members")
                file.seek(0)
                with np.load(file, allow_pickle=False) as archive:
                    data = {k: archive[k] for k in _FIELDS}
            except (BadZipFile, EOFError) as exc:
                raise ValueError("malformed cartridge") from exc
        if any(data[k].dtype != np.dtype(dtype) for k, dtype in _FIELDS.items()):
            raise ValueError("invalid cartridge dtype")
        keys, length, ids, weights, tokens, domains, trust = (data[k] for k in _FIELDS)
        n = len(keys)
        if (
            keys.ndim != 2
            or not 1 <= n <= 500_000
            or keys.shape[1] not in (128, 256)
            or length.shape != ()
            or int(length) != 256
            or ids.shape != (n, 32)
            or weights.shape != ids.shape
            or tokens.shape != (n, 256)
            or domains.shape != (n,)
            or trust.shape != (n,)
        ):
            raise ValueError("expected L256 data")
        if (
            np.any((ids < 0) | (ids > 50256))
            or np.any(tokens > 50256)
            or np.any(domains > 5)
            or not np.all((trust >= 0) & (trust <= 1))
            or not np.all(weights >= 0)
        ):
            raise ValueError("invalid token, signature or provenance")
        for block in (keys, weights):
            lengths = np.linalg.norm(block, axis=1)
            if not np.all(np.abs(lengths - 1) < 1e-5):
                raise ValueError("invalid signature")
        return cls(*(_frozen(x) for x in (keys, ids, weights, tokens, domains, trust)))

    def recall(self, query: Array, count: int = 1) -> NDArray[np.int64]:
        """Topic-space queries only. A CC role vector belongs to a different space."""
        if query.shape != (self.keys.shape[1],) or not 1 <= count <= len(self.keys):
            raise ValueError("incompatible topic key or count")
        candidates = np.flatnonzero(self.trust > 0)
        if count > len(candidates):
            raise ValueError("no trusted result")
        score = self.keys @ unit(query)
        return np.array(candidates[np.argsort(-score[candidates], kind="stable")[:count]], dtype=np.int64)


class Centroids:
    """S2-only sufficient statistics for labeled revisits. The caller owns one writer."""

    def __init__(self, classes: int, width: int) -> None:
        if not 1 <= classes <= 65536 or not 1 <= width <= 4096 or classes * width > 2**24:
            raise ValueError("invalid memory budget")
        self._sums = np.zeros((classes, width), np.float64)
        self._counts = np.zeros(classes, np.uint64)

    @property
    def nbytes(self) -> int:
        return self._sums.nbytes + self._counts.nbytes

    def add(self, index: int, value: Array) -> None:
        if value.shape != self._sums.shape[1:] or not 0 <= index < len(self._counts):
            raise ValueError("invalid observation or class")
        if int(self._counts[index]) >= 2**53:
            raise OverflowError("retire this accumulator")
        self._sums[index] += unit(value)
        self._counts[index] += 1

    def read(self, index: int) -> Array:
        if not 0 <= index < len(self._counts) or self._counts[index] == 0:
            raise KeyError(index)
        return unit(self._sums[index])

    def choose(self, value: Array) -> int:
        observed = np.flatnonzero(self._counts)
        if not len(observed) or value.shape != self._sums.shape[1:]:
            raise ValueError("no usable prototypes")
        return int(observed[np.argmax(unit(self._sums[observed]) @ unit(value))])


class RevisitMemory:
    """Learn clusters from cues and previous feedback without seeing a context id."""

    def __init__(self, width: int = 80, capacity: int = 48) -> None:
        if not 1 <= width <= 4096 or not 1 <= capacity <= 1024:
            raise ValueError("invalid memory size")
        self._totals = np.zeros((capacity, width))
        self._keys = np.zeros_like(self._totals)
        self._votes = np.zeros((capacity, 2))
        self.size = 0

    @property
    def nbytes(self) -> int:
        return self._totals.nbytes + self._keys.nbytes + self._votes.nbytes

    def _check(self, keys: Array) -> None:
        if (
            keys.ndim != 2
            or keys.shape[1] != self._keys.shape[1]
            or not np.all(np.abs(np.linalg.norm(keys, axis=1) - 1) < 1e-8)
        ):
            raise ValueError("unit cues required")

    def learn(self, keys: Array, actions: NDArray[Any], rewards: NDArray[Any]) -> None:
        self._check(keys)
        for v in (actions, rewards):
            if v.shape != (len(keys),) or not np.isin(v, (0, 1)).all():
                raise ValueError("invalid feedback")
        for key, action, reward in zip(keys, actions, rewards, strict=True):
            similarities = self._keys[: self.size] @ key
            if not self.size or (similarities.max() < 0.93 and self.size < len(self._keys)):
                i = self.size
                self.size += 1
            else:
                i = int(similarities.argmax())
            updated = self._totals[i] + key
            self._keys[i] = unit(updated)
            self._totals[i] = updated
            self._votes[i, int(action)] += 2 * int(reward) - 1

    def read(self, query: Array) -> Array:
        self._check(query)
        if not self.size:
            return np.zeros((len(query), 2))
        scores = query @ self._keys[: self.size].T
        return np.asarray(
            self._votes[scores.argmax(axis=1)] * (scores.max(axis=1) > 0.7)[:, None], dtype=np.float64
        )
