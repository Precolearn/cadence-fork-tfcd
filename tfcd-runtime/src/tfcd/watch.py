"""A read-only, causal change detector for an already learned three-site vocabulary."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
from typing import Any

import numpy as np

from .certificates import Array
from .field import CHANNELS, Lexicon, agreement, encode, read_frame
from .grounding import LENGTH, describe
from .journal import Journal

RATE = 25
SPAN = LENGTH // RATE


def recent(x: Array) -> Array:
    """The non-spectral prefix of the learned representation, over the most recent samples."""
    if x.shape != (RATE, 3, 3) or not np.all(np.abs(x) <= 156):
        raise ValueError("one second of bounded three-site data required")
    v = x / 9.80665
    z = np.concatenate((v, np.linalg.norm(v, axis=2, keepdims=True)), axis=2)
    parts = (
        6 * z.mean(axis=0),
        np.log(0.001 + z.std(axis=0)),
        0.7 * np.log(0.001 + np.diff(z, axis=0).std(axis=0)),
    )
    return np.asarray(np.clip(np.concatenate(parts, axis=1), -10, 10).astype("<f4"), dtype=np.float64)


class Watch:
    """One proposal a second. A second consecutive full vote arms the simulator once."""

    def __init__(self, owner: Journal, *, dense: bool = False):
        state = owner.current
        self.book = Lexicon.restore(state.data)
        if (
            self.book.channels != CHANNELS
            or not self.book.groups
            or state.reserved
            or state.tick != self.book.lessons
        ):
            raise ValueError("need a trained three-site vocabulary")
        self.digest = state.digest
        self.dense = dense
        self.names = [word for word, group in self.book.groups.items() for _ in group]
        self.prefix = np.stack([p.vector[:, :12] for group in self.book.groups.values() for p in group])
        self.buffer = np.empty((LENGTH, 3, 3))
        self.proposals: deque[str] = deque(maxlen=SPAN)
        self.previous = -1
        self.seconds = 0
        self.reset()

    def reset(self) -> None:
        self.filled = 0
        self.proposals.clear()
        self.pending: str | None = None
        self.stable: str | None = None

    def accept(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        ns, vectors, gap = read_frame(sample, CHANNELS, self.previous)
        if gap:
            self.reset()
        self.previous = ns
        self.buffer[self.filled] = vectors
        self.filled += 1
        if self.filled % RATE:
            return {"event": "gap", "at_ns": ns} if gap else None
        self.seconds += 1
        difference = self.prefix - recent(self.buffer[self.filled - RATE : self.filled])
        idx = int(np.einsum("ijk,ijk->i", difference, difference).argmin())
        short = self.names[idx]
        self.proposals.append(short)
        msg: dict[str, Any] = dict(
            event="observation",
            clip=self.seconds,
            at_ns=ns,
            sha256=self.digest,
            hop_points=RATE,
            window_points=LENGTH,
            short=short,
            candidate=None,
            agreement=None,
            stable=None,
            feature_calls=0,
            observations={},
            physical_authority=False,
        )
        if self.filled < LENGTH:
            return msg
        candidate = short if self.proposals.count(short) >= 3 and short != self.stable else None
        msg["candidate"] = candidate
        word = None
        if self.dense or candidate:
            sites = msg["observations"]
            for j, k in enumerate(CHANNELS):
                guess = self.book.guess(k, encode(describe(self.buffer[:, j, :], native=True)))
                sites[k] = dict(**asdict(guess), word=guess.word)
            msg["feature_calls"] = len(sites)
            full = agreement(sites["torso"]["word"], sites["leg"]["word"], sites["arm"]["word"])
            if full == candidate:
                word = full
        msg["agreement"] = word
        if word and word == self.pending:
            self.stable = word
            msg["stable"] = word
        self.pending = word
        self.buffer[:-RATE] = self.buffer[RATE:]
        self.filled -= RATE
        return msg
