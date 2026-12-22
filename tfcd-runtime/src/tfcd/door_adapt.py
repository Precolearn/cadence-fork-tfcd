"""Reconsider explanations after contradictions in a stream of physical trials.

A remembered context can change which experiment to try, never what counts as
evidence. Only a single surviving world is eligible for the small archive.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace

from .door_words import ALL, LINKS, SIZE, Lesson, Lexicon

METHODS = ("fixed", "fresh", "whole", "parts")
HISTORY = 4
WIDTH = 1 << LINKS
ONE_ROW = (1 << WIDTH) - 1
COLUMN = ALL // ONE_ROW


@dataclass(frozen=True, slots=True)
class Learner:
    method: str
    state: Lexicon = field(default_factory=Lexicon)
    recent: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.method not in METHODS or not self.state.worlds or self.state.worlds & ~ALL:
            raise ValueError("invalid beliefs")
        if (
            len(self.recent) > HISTORY
            or len(set(self.recent)) != len(self.recent)
            or any(type(i) is not int or not 0 <= i < SIZE for i in self.recent)
            or (self.recent and self.method in ("fixed", "fresh"))
        ):
            raise ValueError("invalid context history")

    def choose(self) -> tuple[Lexicon, str]:
        """Current planning preference, without throwing away alternatives."""
        viable = self.state.worlds
        if not self.recent or viable.bit_count() == 1:
            return self.state, "current"
        archived = rows = cols = 0
        for world in self.recent:
            row, column = divmod(world, WIDTH)
            archived |= 1 << world
            rows |= ONE_ROW << (row * WIDTH)
            cols |= COLUMN << column
        if memorized := viable & archived:
            return replace(self.state, worlds=memorized), "whole"
        if self.method == "parts":
            if both := viable & rows & cols:
                return replace(self.state, worlds=both), "both"
            if either := viable & (rows | cols):
                return replace(self.state, worlds=either), "one"
        return self.state, "current"

    def observe(self, trial: Lesson | None) -> tuple[Learner, bool]:
        if trial is None:
            return self, False
        next_state = self.state.revise(trial)
        if next_state.worlds:
            return replace(self, state=next_state), False
        if self.method == "fixed":
            return self, True
        recent = self.recent
        if self.method in ("whole", "parts") and self.state.worlds.bit_count() == 1:
            old = self.state.worlds.bit_length() - 1
            recent = (*(v for v in recent if v != old), old)[-HISTORY:]
        # Keep the shared form and order of the token slots. Neither a phase
        # identifier nor the true solution is available at a contradiction.
        restart = replace(next_state, worlds=ALL).revise(trial)
        return Learner(self.method, restart, recent), True

    def pack(self) -> bytes:
        return (
            b"TFCDR002"
            + bytes((METHODS.index(self.method), len(self.recent)))
            + struct.pack("<" + "H" * len(self.recent), *self.recent)
            + self.state.pack()
        )

    @classmethod
    def unpack(cls, data: bytes) -> Learner:
        if len(data) < 10 or data[:8] != b"TFCDR002" or data[8] >= len(METHODS) or data[9] > HISTORY:
            raise ValueError("unknown learner format")
        count = data[9]
        split = 10 + 2 * count
        if len(data) < split:
            raise ValueError("truncated archive")
        recent = struct.unpack("<" + "H" * count, data[10:split])
        learner = cls(METHODS[data[8]], Lexicon.unpack(data[split:]), recent)
        if learner.pack() != data:
            raise ValueError("noncanonical learner")
        return learner
