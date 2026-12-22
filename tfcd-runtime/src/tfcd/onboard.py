"""Validate TFCDW001 bursts, check online predictions and restore TFCDB001.

The CLI takes a normal (not instrumented) capture on standard input. The
source is local and trusted. A CRC catches accidents, not a forged origin.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO

from . import brief, edge
from .agent import take
from .intervals import Debounce

MAGIC = b"TFCDW001"
PROBE = b"TFCDW101"
MAX_PACKET = 141
START = edge.Position(-1, 0, Debounce())
ACTIONS = ("unchanged", "added", "replaced", "enabled", "disabled", "removed")


@dataclass(frozen=True, slots=True)
class Forecast:
    second: int
    mask: int
    first: bool
    parent: int
    candidate: int | None
    enabled: bool
    frequent: int
    band: int
    usual: int
    operation: str
    occupied: int

    @property
    def choice(self) -> int:
        return self.candidate if self.enabled and self.candidate is not None else self.parent

    def code(self) -> bytes:
        other = self.parent if self.candidate is None else self.candidate
        return bytes(
            (
                self.parent + 8 * other + 64 * (self.candidate is not None) + 128 * self.enabled,
                self.band + 4 * self.usual + 16 * self.frequent + 128 * self.first,
                ACTIONS.index(self.operation) + 8 * self.occupied,
            )
        )

    def record(self) -> dict[str, object]:
        return {**asdict(self), "choice": self.choice}


def update(hist: dict[int, int], y: int) -> None:
    if hist.get(y) == 31:
        for k in hist:
            hist[k] = hist[k] // 2
    hist[y] = hist.get(y, 0) + 1


def vote(size: int, exclude: int | None, *hist: dict[int, int]) -> int:
    options = [x for x in range(size) if x != exclude]
    for counts in hist:
        top = max(counts.get(x, 0) for x in options)
        options = [x for x in options if counts.get(x, 0) == top]
    return min(options)


@dataclass(slots=True)
class Branch:
    outcomes: dict[int, int] = field(default_factory=dict)
    score: int = 0
    granted: bool = False


@dataclass(slots=True)
class Predictor:
    """Host reconstruction from previous *emitted* predictions, using sparse counts."""

    past: Forecast | None = None
    prior: int | None = None
    popularity: dict[int, int] = field(default_factory=dict)
    following: dict[int, dict[int, int]] = field(default_factory=dict)
    waiting: dict[int, int] = field(default_factory=dict)
    durations: dict[int, dict[int, int]] = field(default_factory=dict)
    pairs: OrderedDict[tuple[int, int], Branch] = field(default_factory=OrderedDict)

    def gap(self) -> None:
        self.past = None
        self.prior = None

    def reward(self, old: Forecast, y: int) -> str:
        if self.prior is None:
            return "unchanged"
        key = (self.prior, old.mask)
        change = "unchanged"
        if key not in self.pairs:
            if old.parent == y:
                return change
            change = "added"
            if len(self.pairs) >= 8:
                self.pairs.popitem(last=False)
                change = "replaced"
            self.pairs[key] = Branch()
        else:
            branch = self.pairs[key]
            self.pairs.move_to_end(key)
            branch.score = min(3, branch.score + int(old.candidate == y) - int(old.parent == y))
            if branch.score <= -2:
                del self.pairs[key]
                return "removed"
            if branch.score >= 2 and not branch.granted:
                branch.granted = True
                change = "enabled"
            elif branch.score <= 0 and branch.granted:
                branch.granted = False
                change = "disabled"
        update(self.pairs[key].outcomes, y)
        return change

    def predict(self, at: int, y: int) -> Forecast:
        old = self.past
        if type(y) is not int or y not in range(8) or type(at) is not int or at < 2:
            raise ValueError("invalid confirmation")
        action = "unchanged"
        child = None
        if old is not None:
            elapsed = at - old.second
            if old.mask == y or elapsed < 2:
                raise ValueError("invalid transition")
            band = sum(elapsed > k for k in (2, 4, 8))
            action = self.reward(old, y)
            update(self.popularity, y)
            update(self.following.setdefault(old.mask, {}), y)
            update(self.waiting, band)
            update(self.durations.setdefault(old.mask, {}), band)
            child = self.pairs.get((old.mask, y))
        local = self.following.get(y, {})
        freq = self.popularity
        self.prior = old.mask if old else None
        self.past = Forecast(
            at,
            y,
            old is None,
            vote(8, y, local, freq),
            vote(8, y, child.outcomes, local, freq) if child else None,
            bool(child and child.granted),
            vote(8, y, freq),
            vote(4, None, self.durations.get(y, {}), self.waiting),
            vote(4, None, self.waiting),
            action,
            len(self.pairs),
        )
        return self.past

    def observe(self, item: edge.Packet) -> Forecast | None:
        if item.cause == edge.FIRST:
            self.gap()
        if item.cause == edge.CHANGE:
            return self.predict(item.cursor.saved, item.rows[0].activity)
        return None


@dataclass(frozen=True, slots=True)
class Block:
    payload: bytes
    seconds: int
    terminal: bool
    frames: int
    end: edge.Position
    forecast: Forecast | None


def checked(data: bytes, before: edge.Position) -> bytes:
    return data + edge.CHECK.pack(zlib.crc32(data, zlib.crc32(brief.prefix(before))))


def seal(body: bytes, before: edge.Position, number: int, terminal: bool) -> bytes:
    return checked(bytes([6 + len(body), number + 128 * terminal]) + body, before)


class Reader:
    """Do not publish any seconds from an incomplete or inconsistent block."""

    def __init__(self, start: edge.Position = START):
        self.position = start
        self.frames = 0
        self.model = Predictor()
        self.done = False

    def decode(self, raw: bytes) -> Block:
        if self.done:
            raise RuntimeError("session has ended")
        if (
            len(raw) < 8
            or len(raw) > MAX_PACKET
            or len(raw) != raw[0]
            or raw != checked(raw[:-4], self.position)
        ):
            raise ValueError("invalid burst size, checksum or starting point")
        number = raw[1] & 127
        terminal = bool(raw[1] & 128)
        if (
            not 0 <= number <= edge.LIMIT
            or (terminal and number == edge.LIMIT)
            or (not terminal and not number)
        ):
            raise ValueError("invalid number of records")
        body = raw[2:-4]
        offset = 0
        output = bytearray()
        cursor = self.position
        frames = self.frames
        prediction = None
        model = self.model
        for i in range(number + int(terminal)):
            if offset + 2 > len(body):
                raise ValueError("missing row")
            tag = brief.HEADER.unpack_from(body, offset)[0]
            n = brief.length(tag) - 4
            if offset + n > len(body) or (tag == brief.STOP) != (i == number):
                raise ValueError("unexpected row or end marker")
            row = checked(body[offset : offset + n], cursor)
            item = brief.decode(row, cursor, frames)
            offset += n
            if i < number:
                forced = item.cause in (edge.FIRST, edge.CHANGE) or i + 1 == edge.LIMIT
                if forced != (i + 1 == number and not terminal):
                    raise ValueError("invalid release boundary")
                if item.cause in (edge.FIRST, edge.CHANGE):
                    model = deepcopy(model)
                    prediction = model.observe(item)
                    if prediction:
                        if body[offset : offset + 3] != prediction.code():
                            raise ValueError("forecast discrepancy")
                        offset += 3
            output.extend(row)
            cursor, frames = item.cursor, item.frames
        if offset != len(body):
            raise ValueError("trailing or missing fields")
        self.position, self.frames, self.model, self.done = cursor, frames, model, terminal
        return Block(bytes(output), number, terminal, frames, cursor, prediction)


def decode(source: BinaryIO, start: edge.Position = START) -> Iterator[Block]:
    if take(source, 8) != MAGIC:
        raise ValueError("normal TFCDW001 required")
    reader = Reader(start)
    while not reader.done:
        lead = take(source, 1)
        if not lead or not 8 <= lead[0] <= MAX_PACKET:
            raise ValueError("no valid block length or end")
        block = reader.decode(lead + take(source, lead[0] - 1))
        if reader.done and take(source, 1):
            raise ValueError("data following end")
        yield block


def convert(
    source: BinaryIO, output: BinaryIO, log: BinaryIO | None = None, start: edge.Position = START
) -> None:
    def send(stream: BinaryIO, chunk: bytes) -> None:
        if stream.write(chunk) != len(chunk):
            raise OSError("short write")
        stream.flush()

    started = False
    for block in decode(source, start):
        if not started:
            send(output, brief.MAGIC)
            started = True
        if block.forecast and log is not None:
            send(log, (json.dumps(block.forecast.record(), sort_keys=True) + "\n").encode())
        send(output, block.payload)


def position(token: str) -> edge.Position:
    try:
        stamp, total, a, b = map(int, token.split(":"))
        pos = edge.Position(stamp, total, Debounce.read([None if x == 255 else x for x in (a, b)]))
        continuous = 0 if a == 255 else (1 if a == b else 2)
        if pos.token() != token or not (
            pos == START
            or (
                total > continuous
                and 0 <= stamp < 2**63
                and b != 255
                and 768000001 * total + 31999999 * continuous <= stamp + 1
            )
        ):
            raise ValueError("invalid cursor")
        return pos
    except (TypeError, ValueError) as e:
        raise ValueError("expected a canonical progress token") from e


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--position", type=position, default=START)
    args.add_argument("--forecasts", type=Path)
    opts = args.parse_args()
    try:
        with opts.forecasts.open("xb") if opts.forecasts else nullcontext() as log:
            convert(sys.stdin.buffer, sys.stdout.buffer, log, opts.position)
    except (OSError, ValueError) as e:
        args.exit(2, f"capture rejected ({e})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
