"""Infer reusable motor phrases around a change of heading and one step.

The grammar allows a balanced series of turns before reorienting, a second
one after reorienting, and a pause after the motor action. All placement and
length choices are inferred from the trace, independently of the vocabulary.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from .action_trace import Stroke
from .tiles import LEFT, RIGHT, WAIT

MAX_EXTRA = 8


class Phrase(NamedTuple):
    enter: bytes
    approach: bytes
    rest: int

    def emit(self, turn: bytes, motor: int) -> bytes:
        return self.enter + turn + self.approach + bytes([motor]) + bytes([WAIT]) * self.rest


PLAIN = Phrase(b"", b"", 0)


def angle(turns: bytes) -> int:
    return (turns.count(RIGHT) - turns.count(LEFT)) % 4


@lru_cache(maxsize=1024)
def possibilities(turns: bytes, delta: int, pause: int) -> frozenset[Phrase]:
    """Enumerate every decomposition with a shortest turn between two neutral sequences."""
    n = min(delta, 4 - delta)
    if len(turns) - n > MAX_EXTRA or pause > MAX_EXTRA:
        return frozenset()
    result = set()
    for i in range(len(turns) - n + 1):
        x = turns[:i]
        y = turns[i + n :]
        if angle(x) == angle(y) == 0 and angle(turns[i : i + n]) == delta:
            result.add(Phrase(x, y, pause))
    return frozenset(result)


def decompose(data: tuple[Stroke, ...]) -> tuple[frozenset[Phrase], int]:
    patterns = possibilities(data[0].turns, data[0].delta, data[0].pause)
    for stroke in data[1:]:
        patterns = patterns & possibilities(stroke.turns, stroke.delta, stroke.pause)
    if not patterns:
        raise ValueError("no consistent motor phrase")
    # A 180 degree turn has two equally short spellings. Ignore an example
    # that cannot distinguish them. Remember conflicting demonstrations.
    reversal = 0
    for s in data:
        if s.delta == 2:
            spellings = {s.turns[len(t.enter)] for t in patterns}
            if len(spellings) == 1:
                reversal |= 1 << next(iter(spellings))
    return patterns, reversal


def turn_to(heading: int, desired: int, reversal: int) -> bytes | None:
    delta = (desired - heading) % 4
    if delta == 0:
        return b""
    if delta == 2:
        if reversal not in (1, 2):
            return None
        return bytes([LEFT if reversal == 1 else RIGHT]) * 2
    return bytes([RIGHT if delta == 1 else LEFT])
