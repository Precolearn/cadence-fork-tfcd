"""Bounded event batches sent by the sensor-side encoder.

A checksum detects ordinary transport damage, never the truth or the identity of
a sender. The source and ordered transport are trusted. Validate an entire batch
against the last committed position before exposing even its first sample.
"""

from __future__ import annotations

import argparse
import os
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING, BinaryIO

from .agent import progress, take
from .artifacts import BIN, HOME, digest
from .intake import Summary
from .intervals import GAP, Debounce
from .rhythm import MAX

if TYPE_CHECKING:
    from .lab import Lab

MAGIC = b"TFCDE001"
LIMIT = 12
HEADER = Struct("<BBBBQqIBB2sII")
ROW = Struct("<qIB")
CHECK = Struct("<I")
FIRST, CHANGE, FULL, END = 1, 2, 3, 4
UNKNOWN = 255
MIN = 32_000_000
MAX_STEP = 48_000_000


def byte(v: int | None) -> int:
    return UNKNOWN if v is None else v


@dataclass(frozen=True, slots=True)
class Position:
    through: int
    saved: int
    pulse: Debounce

    def token(self) -> str:
        return f"{self.through}:{self.saved}:{byte(self.pulse.stable)}:{byte(self.pulse.seen)}"


def position(lab: Lab) -> Position:
    current = progress(lab)
    live = lab.mind.living
    return Position(current["through"], current["saved"], live.study.pulse if live else Debounce())


@dataclass(frozen=True, slots=True)
class Packet:
    cause: int
    rows: tuple[Summary, ...]
    cursor: Position
    frames: int
    pending: int
    discarded: int
    additions: int
    early: int
    size: int


def skipped_bound(dropped: int) -> int:
    # Fragments contain at most 24 readings each. No site can finish
    # on the first reading. Concentrate the fragments to maximize skipped work.
    full, tail = divmod(dropped, 24)
    return 3 * (22 * full + max(tail - 2, 0))


def decode(raw: bytes, before: Position, frames: int) -> Packet:
    if len(raw) < HEADER.size + CHECK.size or len(raw) > 196:
        raise ValueError("invalid batch length")
    cause, n, pending, limit, saved, prior, tail, stable, seen, pad, work, early = HEADER.unpack_from(raw)
    if (
        limit != LIMIT
        or n > LIMIT
        or cause not in (FIRST, CHANGE, FULL, END)
        or len(raw) != HEADER.size + n * ROW.size + CHECK.size
        or pad != b"\x00\x00"
        or pending >= 25
        or (cause != END and (pending or tail or not n))
    ):
        raise ValueError("bad batch format")
    if zlib.crc32(raw[:-4]) != CHECK.unpack_from(raw, len(raw) - 4)[0]:
        raise ValueError("damaged batch")
    pulse = before.pulse
    if (prior, saved, stable, seen) != (
        before.through,
        before.saved,
        byte(pulse.stable),
        byte(pulse.seen),
    ) or saved + n > MAX:
        raise ValueError("different batch position")
    rows = []
    discarded = tail
    last = prior
    actual = frames
    active = 0
    partial_hits = 3 * (tail // 2 + int(pending >= 2))
    skips = skipped_bound(tail) + skipped_bound(pending)
    trigger = 0
    for i in range(n):
        stamp, drop, code = ROW.unpack_from(raw, HEADER.size + i * ROW.size)
        first = bool(code & GAP)
        mask = code & 7
        delta = stamp - last
        if (
            trigger
            or code & ~0x37
            or stamp < 0
            or stamp <= last
            or (first and delta < 24 * MIN + 1 + drop)
            or (not first and (last < 0 or drop or not 25 * MIN <= delta <= 25 * MAX_STEP))
        ):
            raise ValueError("invalid sensor time or boundary")
        pulse, changed = pulse.sample(code & 0x17)
        if changed != bool(code & 32):
            raise ValueError("incorrect local confirmation")
        active += mask.bit_count()
        partial_hits += 3 * (drop // 2)
        skips += skipped_bound(drop)
        trigger = FIRST if first else CHANGE if changed else FULL if i + 1 == LIMIT else 0
        last = stamp
        actual += 25 + drop
        discarded += drop
        rows.append(Summary(actual, stamp, mask, first, drop))
    if (trigger or END) != cause:
        raise ValueError("incorrect delivery condition")
    actual += tail + pending
    length = actual - frames
    # For a complete second each early hit must mark one of the
    # reported active sites and skip 1..23 additions. A cut may also
    # interrupt work immediately after a hit. No axis data is present
    # here, so these are necessary conditions only.
    missed = 3 * length - work
    if (
        early > active + partial_hits
        or work < 2 * early
        or not max(0, early - partial_hits) <= missed <= min(23 * early, 23 * active + skips)
        or (tail and not pending)
        or (length and not work)
        or (pending and last + tail + 1 + (pending - 1) * MIN > MAX)
    ):
        raise ValueError("impossible work counts")
    return Packet(
        cause,
        tuple(rows),
        Position(last, saved + n, pulse),
        actual,
        pending,
        discarded,
        work,
        early,
        len(raw),
    )


class Reader:
    def __init__(self, source: BinaryIO, start: Position):
        if take(source, len(MAGIC)) != MAGIC:
            raise ValueError("wrong sensor-side packet header")
        self.source = source
        self.position = start
        self.frames = 0
        self.done = False

    def receive(self) -> Packet:
        if self.done:
            raise RuntimeError("already closed")
        head = take(self.source, HEADER.size)
        if len(head) != HEADER.size or head[1] > LIMIT:
            raise ValueError("missing or invalid release")
        extra = take(self.source, head[1] * ROW.size + CHECK.size)
        packet = decode(head + extra, self.position, self.frames)
        if packet.cause == END:
            if take(self.source, 1):
                raise ValueError("trailing data after end")
            self.done = True
        self.position = packet.cursor
        self.frames = packet.frames
        return packet


def executable() -> Path:
    names = ("libtfcd_edge.so", "bin/tfcd_edge.h", "bin/tfcd-edge")
    if (BIN / "edge.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / item)}  {item}" for item in names
    ]:
        raise ValueError("different edge artifacts")
    return BIN / "tfcd-edge"


def main() -> int:
    p = argparse.ArgumentParser(description="三處加速度前端。從標準輸入讀 TFCDI001，輸出 TFCDE001")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--state", type=Path, metavar="STORE", help="只讀取已建立的主機記憶位置")
    group.add_argument("--resume", metavar="POSITION", help="指定 --state 取得的起點")
    a = p.parse_args()
    try:
        if a.state is not None:
            from .journal import journal
            from .lab import Lab

            with journal(a.state) as j:
                print(position(Lab(j, 200)).token())
            return 0
        if sys.stdin.isatty() or sys.stdout.isatty():
            p.error("請從管線讀 TFCDI001，並用管線或檔案收取二進位輸出")
        program = executable()
        args = [str(program)]
        if a.resume is not None:
            args.append(a.resume)
        os.execv(program, args)
    except (OSError, ValueError, RuntimeError) as e:
        print("無法啟動感測前端。請核對記憶目錄或已安裝的接收程式。", type(e).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
