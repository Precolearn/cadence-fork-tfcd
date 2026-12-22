"""Compact TFCDB001 records. One complete second is visible immediately.

The short record includes the previous observation in its checksum input.
Trust the local producer. A checksum is neither an identity nor a guarantee
that unrelated measurements can be distinguished.
"""

from __future__ import annotations

import ctypes as ct
import zlib
from dataclasses import replace
from pathlib import Path
from struct import Struct
from typing import BinaryIO

from . import edge
from .agent import take
from .artifacts import BIN, HOME, digest

MAGIC = b"TFCDB001"
STAMP = 1 << 15
FRAGMENTS = 1 << 14
STOP = 65535
SECOND = 1_000_000_000
HEADER = Struct("<H")
PRIOR = Struct("<QqBB")
TIME = Struct("<q")
COUNTS = Struct("<III")
MAX_PACKET = 26
ABI = 0x5446434442000001


def length(tag: int) -> int:
    if tag == STOP:
        return 19
    if tag & FRAGMENTS:
        if not (tag & STAMP and tag & 8) or tag & 0x3FE0:
            raise ValueError("invalid fragment flags")
        return MAX_PACKET
    if tag & 8 and not tag & STAMP:
        raise ValueError("a segment needs an absolute time")
    return 14 if tag & STAMP else 6


def prefix(position: edge.Position) -> bytes:
    return PRIOR.pack(
        position.saved, position.through, edge.byte(position.pulse.stable), edge.byte(position.pulse.seen)
    )


def decode(raw: bytes, before: edge.Position, frames: int) -> edge.Packet:
    """Check the wire record, then reuse the existing physical bounds on one row."""
    if len(raw) < 6:
        raise ValueError("short record")
    tag = HEADER.unpack_from(raw)[0]
    if len(raw) != length(tag):
        raise ValueError("record size")
    expected = zlib.crc32(prefix(before) + raw[:-4])
    if expected != edge.CHECK.unpack_from(raw, len(raw) - 4)[0]:
        raise ValueError("damaged record or different source position")
    row = b""
    tail = pending = 0
    # END permits a short, unconfirmed row in the shared validator. A
    # nonempty returned row is always an observation, never a stream end.
    cause = edge.END
    if tag == STOP:
        pending = raw[2]
        tail, work, early = COUNTS.unpack_from(raw, 3)
    else:
        first = bool(tag & 8)
        confirmed = bool(tag & 16)
        if tag & STAMP:
            stamp = TIME.unpack_from(raw, 2)[0]
            if stamp < 0 or (not first and stamp == before.through + SECOND):
                raise ValueError("noncanonical timestamp")
        else:
            stamp = before.through + SECOND
            if stamp > 2**63 - 1:
                raise ValueError("counter overflow")
        if tag & FRAGMENTS:
            drop, work, early = COUNTS.unpack_from(raw, 10)
            if not drop:
                raise ValueError("unnecessary fragmentation")
        else:
            drop, work, early = 0, (tag >> 7) & 127, (tag >> 5) & 3
        code = (tag & 7) | (int(first) << 4) | (int(confirmed) << 5)
        cause = edge.FIRST if first else edge.CHANGE if confirmed else edge.END
        row = edge.ROW.pack(stamp, drop, code)
    header = edge.HEADER.pack(
        cause,
        int(bool(row)),
        pending,
        edge.LIMIT,
        before.saved,
        before.through,
        tail,
        edge.byte(before.pulse.stable),
        edge.byte(before.pulse.seen),
        bytes(2),
        work,
        early,
    )
    expanded = header + row
    checked = edge.decode(expanded + edge.CHECK.pack(zlib.crc32(expanded)), before, frames)
    if row and cause == edge.END:
        # 0 denotes a non-triggering single observation, not an EOF.
        return replace(checked, cause=0, size=len(raw))
    return replace(checked, size=len(raw))


class Reader:
    def __init__(self, source: BinaryIO, start: edge.Position):
        if take(source, len(MAGIC)) != MAGIC:
            raise ValueError("expected TFCDB001")
        self.source = source
        self.position = start
        self.frames = 0
        self.done = False

    def receive(self) -> edge.Packet:
        if self.done:
            raise RuntimeError("stream has ended")
        head = take(self.source, 2)
        if len(head) != 2:
            raise ValueError("unclean end")
        n = length(HEADER.unpack(head)[0])
        p = decode(head + take(self.source, n - 2), self.position, self.frames)
        if p.cause == edge.END:
            if take(self.source, 1):
                raise ValueError("data after clean end")
            self.done = True
        self.position = p.cursor
        self.frames = p.frames
        return p


def executable() -> Path:
    items = ("libtfcd_brief.so", "bin/tfcd_brief.h", "bin/tfcd-brief-send")
    if (BIN / "brief.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / k)}  {k}" for k in items
    ]:
        raise ValueError("different sender artifacts")
    return BIN / "tfcd-brief-send"


class Encoder:
    """Use the same allocation-free Rust implementation as the C adapter."""

    def __init__(self, start: edge.Position):
        executable()
        lib = ct.CDLL(str(HOME / "libtfcd_brief.so"))
        lib.tfcd_brief_abi.restype = ct.c_uint64
        lib.tfcd_brief_size.restype = ct.c_size_t
        self.state = (ct.c_uint64 * 20)()
        self.out = (ct.c_uint8 * MAX_PACKET)()
        self.bytes = int(lib.tfcd_brief_size())
        if lib.tfcd_brief_abi() != ABI or not 0 < self.bytes <= ct.sizeof(self.state):
            raise RuntimeError("brief ABI")
        begin = lib.tfcd_brief_init
        begin.restype = ct.c_int32
        begin.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int64, ct.c_uint64, ct.c_uint8, ct.c_uint8]
        self._next = lib.tfcd_brief_push
        self._next.restype = ct.c_int32
        self._next.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
        if (
            type(start.saved) is not int
            or type(start.through) is not int
            or not 0 <= start.saved < 2**63
            or not -1 <= start.through < 2**63
            or any(
                x is not None and (type(x) is not int or not 0 <= x < 8)
                for x in (start.pulse.stable, start.pulse.seen)
            )
            or begin(
                self.state,
                ct.sizeof(self.state),
                start.through,
                start.saved,
                edge.byte(start.pulse.stable),
                edge.byte(start.pulse.seen),
            )
        ):
            raise ValueError("invalid starting position")

    def next(self, frame: bytes | None) -> bytes:
        if frame is not None and (type(frame) is not bytes or len(frame) != 28):
            raise ValueError("expected exactly one TFCDI001 frame")
        n = self._next(self.state, frame, 28 if frame is not None else 0, self.out, MAX_PACKET)
        if n not in ((19,) if frame is None else (0, 6, 14, MAX_PACKET)):
            raise ValueError("rejected input or closed encoder")
        return bytes(self.out[:n]) if n else b""
