"""Apply the order of a demonstrated construction to separately named, observed events."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import NamedTuple

from .constructions import MAX_OUT, Answer, Unit
from .experience import PUBLIC, Experience, tape
from .intervals import Debounce, Event
from .living import Life
from .patterns import MAX, POSITIONS
from .utterance import Workbook, spelling

BLOCK = 32768


def interpret(book: Workbook, state: Life, text: str) -> Answer:
    query = tuple(spelling(text))
    # A fresh parser with a different lexicon. No facts about the new phrases are provided.
    syntax = book.taught()
    atoms = {tuple(w): Unit(tuple(w), (p.rule,), len(p.samples)) for w, p in state.named.items()}
    if any(
        any(query[i : i + len(k)] == k for i in range(len(query)))
        for k in atoms.keys() & syntax.atoms.keys()
    ):
        return Answer("collision", ())
    syntax.atoms = atoms
    syntax.longest = max(map(len, atoms), default=1)
    return syntax.interpret(query, recall=False)


@lru_cache(maxsize=72)
def _page(kind: str, start: int, init: Debounce) -> tuple[Debounce, tuple[Event, ...]]:
    # Only complete, previously observed blocks of public recordings reach this cache.
    return _decode(tape(kind)[start : start + BLOCK], start, init)


def _decode(raw: bytes, base: int, current: Debounce) -> tuple[Debounce, tuple[Event, ...]]:
    out = []
    for i, value in enumerate(raw, base + 1):
        first = current.stable is None
        current, confirmed = current.sample(value)
        if confirmed:
            out.append(Event(i, value, first))
    return current, tuple(out)


def observed(source: Experience) -> Iterator[Event]:
    if source.kind not in PUBLIC:
        for item in source.history:
            yield Event(item.at, item.value, item.predicted is None)
        return
    at = 0
    current = Debounce()
    while at + BLOCK <= source.cursor:
        current, events = _page(source.kind, at, current)
        yield from events
        at += BLOCK
    # Never derive a counter from the unseen part of the current page.
    _, events = _decode(tape(source.kind)[at : source.cursor], at, current)
    yield from events


class Occurrence(NamedTuple):
    start: int
    end: int
    values: tuple[int, ...]


class Matches(NamedTuple):
    total: int
    separate: int
    first: Occurrence | None
    last: Occurrence | None


def encode(events: tuple[Event, ...]) -> bytes:
    """Zero denotes a break, otherwise distance to the nearest same state, saturated at MAX."""
    out = bytearray()
    last: dict[int, int] = {}
    for i, e in enumerate(events):
        if e.first:
            last.clear()
        distance = i - last.get(e.state, i - MAX)
        if distance == 1:
            raise ValueError("consecutive equal events")
        out.append(0 if e.first else min(distance, MAX))
        last[e.state] = i
    return bytes(out)


@lru_cache(maxsize=256)
def pattern(words: tuple[str, ...]) -> re.Pattern[bytes]:
    if not 1 <= len(words) <= MAX_OUT or any(s not in POSITIONS for s in words):
        raise ValueError("invalid search expression")
    # The first point can be any state. Each join shares exactly one endpoint.
    parts = [b"."]
    for word in words:
        seen = {word[0]: 0}
        for i, token in enumerate(word[1:], 1):
            if token in seen:
                parts.append(bytes((i - seen[token],)))
            else:
                # New here iff the preceding equal state lies strictly before this clause.
                parts.append(b"[" + bytes((i + 1,)) + b"-" + bytes((MAX,)) + b"]")
            seen[token] = i
    return re.compile(b"(?=" + b"".join(parts) + b")")


class Index(NamedTuple):
    events: tuple[Event, ...]
    code: bytes

    @classmethod
    def build(cls, events: Iterable[Event]) -> Index:
        data = tuple(events)
        return cls(data, encode(data))

    def instances(self, words: tuple[str, ...]) -> Iterator[tuple[int, int]]:
        probe = pattern(words)
        length = 1 + sum(len(s) - 1 for s in words)
        for item in probe.finditer(self.code):
            start = item.start()
            yield start, start + length

    def locate(self, words: tuple[str, ...]) -> Matches:
        count = independent = next_start = 0
        first = last = None

        def value(pair: tuple[int, int] | None) -> Occurrence | None:
            if pair is None:
                return None
            i, j = pair
            rows = self.events[i:j]
            return Occurrence(rows[0].at, rows[-1].at, tuple(e.state for e in rows))

        for hit in self.instances(words):
            if first is None:
                first = hit
            last = hit
            count += 1
            if hit[0] >= next_start:
                independent += 1
                next_start = hit[1]
        return Matches(count, independent, value(first), value(last))
