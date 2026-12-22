"""Optional, byte-bounded chronology of confirmed events in a single private stream.

The initial row has zero encoded delay and a separate absolute cursor. Subsequent
rows store delay minus two (debounce requires two input seconds). Times are
ordinals of accepted complete seconds. No raw vectors or wall clock timestamps.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self

from .experience import Frame
from .intervals import Event
from .living import LIVE, Life
from .rhythm import number

CAPACITY = 4096


def event(row: Frame) -> Event:
    return Event(row.at, row.value, row.predicted is None)


def _encode(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative interval")
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


def _take(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    # 63-bit cursor plus 4 bits of flags needs at most ten groups of seven.
    for index in range(offset, min(len(data), offset + 10)):
        b = data[index]
        value |= (b & 127) << (7 * (index - offset))
        if b < 128:
            if b == 0 and index != offset:
                raise ValueError("noncanonical delay")
            return value, index + 1
    raise ValueError("incomplete delay")


@dataclass(frozen=True, slots=True)
class Chronicle:
    total: int = 0
    dropped: int = 0
    start: int = 0
    end: int = 0
    data: bytes = b""

    @property
    def size(self) -> int:
        return self.total - self.dropped

    def events(self) -> Iterator[Event]:
        offset = 0
        at = self.start
        prev = None
        while offset < len(self.data):
            value, offset = _take(self.data, offset)
            y = value & 7
            first = bool(value & 8)
            if prev is not None:
                at = number(at + (value >> 4) + 2)
                if y == prev and not first:
                    raise ValueError("unconfirmed change")
            elif value >= 16 or (not first and not self.dropped):
                raise ValueError("invalid beginning")
            yield Event(at, y, first)
            prev = y

    def push(self, entry: Event) -> Chronicle:
        if (
            type(entry.first) is not bool
            or number(entry.at) < (self.end + 2 if self.data else 2 * (self.total + 1))
            or (not self.total and not entry.first)
        ):
            raise ValueError("invalid event")
        if self.data and not entry.first:
            offset = len(self.data) - 1
            while offset and self.data[offset - 1] >= 128:
                offset -= 1
            if self.data[offset] & 7 == entry.state:
                raise ValueError("unchanged state")
        delay = entry.at - self.end - 2 if self.data else 0
        code = (delay << 4) | (int(entry.first) << 3) | number(entry.state, 7)
        data = self.data + _encode(code)
        start = self.start or entry.at
        dropped = self.dropped
        while len(data) > CAPACITY:
            # Remove an entire event, then make the new first timestamp absolute.
            next_value, past = _take(data, 1)
            data = bytes([next_value & 15]) + data[past:]
            start += (next_value >> 4) + 2
            dropped += 1
        return Chronicle(self.total + 1, dropped, start, entry.at, data)

    @classmethod
    def attach(cls, state: Life) -> Chronicle:
        if state.study.kind != LIVE:
            raise ValueError("requires a private stream")
        rows = state.study.history
        unseen = state.changes - len(rows)
        log = cls(unseen, unseen)
        for row in rows:
            log = log.push(event(row))
        return log

    def follow(self, state: Life) -> Chronicle:
        """A durable reader commits at most one new confirmation at a time."""
        if state.study.kind != LIVE:
            raise ValueError("wrong stream")
        if state.changes == self.total + 1:
            return self.push(event(state.study.history[-1]))
        if state.changes != self.total or (self.total and state.study.history[-1].at != self.end):
            raise ValueError("missing event")
        return self

    def pack(self) -> list[Any]:
        return [self.total, self.dropped, self.start, self.end, b64encode(self.data).decode("ascii")]

    @classmethod
    def read(cls, raw: list[Any], state: Life | None) -> Self:
        if not state or state.study.kind != LIVE:
            raise ValueError("missing private stream")
        x = state.study
        total, dropped, start, end, code = raw
        if (
            number(total) != state.changes
            or number(dropped, total) > total - len(x.history)
            or number(start, x.cursor) > number(end, x.cursor)
            or not isinstance(code, str)
            or len(code) > ((CAPACITY + 2) // 3) * 4
        ):
            raise ValueError("invalid chronology header")
        data = b64decode(code, validate=True)
        out = cls(total, dropped, start, end, data)
        if len(data) > CAPACITY or out.pack() != raw:
            raise ValueError("noncanonical chronology")
        events = tuple(out.events())
        if (
            len(events) != out.size
            or (events and (start < 2 * (dropped + 1) or events[-1].at != end))
            or (not events and (start or end))
            or (x.history and tuple(map(event, x.history)) != events[-len(x.history) :])
        ):
            raise ValueError("wrong chronology suffix")
        # An omitted prefix must include at least the first segment's beginning.
        starts = total - x.stats.scored - sum(e.first for e in events)
        if not int(bool(dropped)) <= starts <= dropped:
            raise ValueError("inconsistent segment count")
        recent = x.engine.memory.events
        for index, entry in enumerate(reversed(events[-len(recent) :])):
            actual = recent[-1 - index]
            # The fixed-size predictor also marks the left edge of a truncated
            # window as a reset. It is not evidence of a real segment boundary.
            edge = total > len(recent) and index + 1 == len(recent)
            if entry.state != actual % 8 or (not edge and entry.first != (actual >= 8)):
                raise ValueError("inconsistent predictor history")
        return out
