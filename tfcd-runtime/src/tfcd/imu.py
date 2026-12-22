"""Versioned accelerometer transport. Every byte of the input is checked.

The header identifies the record interpretation. It does not authenticate a
producer or recover corruption. Use a reliable byte stream and keep uncommitted
records (including cut markers) until the receiver confirms durable progress.
"""

from __future__ import annotations

import ctypes as ct
import struct
from functools import lru_cache
from typing import BinaryIO

from .artifacts import BIN, HOME, digest
from .field import read_frame
from .motion_stream import MAX_LINE, decode
from .movement import CHANNELS, SCALE, SECOND

HEADER = b"TFCDI001"
RECORD = struct.Struct("<q9hH")
ABI = 0x5446434449000001
PENDING = 2**32 - 1
WINDOW = ct.c_uint64 * 14


class Reading(ct.Structure):
    _fields_ = [
        ("stamp", ct.c_int64),
        *((k, ct.c_uint32) for k in ("dropped", "pending", "mask", "first", "additions", "early")),
    ]


@lru_cache(maxsize=1)
def library() -> ct.CDLL:
    names = ("libtfcd_imu.so", "bin/tfcd_imu.h")
    if (BIN / "imu.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / n)}  {n}" for n in names
    ]:
        raise ValueError("different IMU reducer")
    dll = ct.CDLL(str((HOME / names[0]).resolve(strict=True)))
    dll.tfcd_imu_abi.argtypes = []
    dll.tfcd_imu_abi.restype = ct.c_uint64
    dll.tfcd_imu_size.argtypes = [ct.c_uint32]
    dll.tfcd_imu_size.restype = ct.c_size_t
    if (
        dll.tfcd_imu_abi() != ABI
        or dll.tfcd_imu_size(0) != ct.sizeof(WINDOW)
        or dll.tfcd_imu_size(1) != ct.sizeof(Reading)
        or ct.alignment(WINDOW) != 8
        or ct.alignment(Reading) != 8
    ):
        raise ValueError("unknown accelerometer ABI")
    dll.tfcd_imu_init.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int64]
    dll.tfcd_imu_init.restype = ct.c_uint32
    dll.tfcd_imu_push.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.POINTER(Reading)]
    dll.tfcd_imu_push.restype = ct.c_uint32
    return dll


def clock(t: int) -> None:
    if type(t) is not int or not -1 <= t < 2**63:
        raise ValueError("invalid previous timestamp")


class Window:
    """Each returned Reading owns its storage. There is no pointer into the input."""

    def __init__(self, previous: int = -1):
        clock(previous)
        lib = library()
        self._data = WINDOW()
        if lib.tfcd_imu_init(self._data, ct.sizeof(self._data), previous):
            raise ValueError("invalid sampling state")
        self._push = lib.tfcd_imu_push
        self.pending = 0
        self.last = previous

    @property
    def room(self) -> int:
        return RECORD.size * (SECOND - self.pending)

    def feed(self, block: bytes) -> Reading:
        if type(block) is not bytes:
            raise ValueError("expected immutable bytes")
        result = Reading()
        rc = self._push(self._data, block, len(block), ct.byref(result))
        if rc:
            raise ValueError(f"accelerometer packet fault {rc}")
        self.last = result.stamp
        self.pending = result.pending
        return result


class Encoder:
    """Use the exact fixed point rounding of the existing JSONL reader."""

    def __init__(self, previous: int = -1):
        clock(previous)
        self.last = previous
        self.cut = False

    def encode(self, raw: bytes) -> bytes:
        row = decode(raw)
        if set(row) == {"segment"} and row["segment"] is True:
            self.cut = True
            return b""
        stamp, vectors, _ = read_frame(row, CHANNELS, self.last)
        block = RECORD.pack(stamp, *(round(x * SCALE) for v in vectors for x in v), self.cut)
        self.last = stamp
        self.cut = False
        return block


def encode(source: BinaryIO, target: BinaryIO) -> None:
    encoder = Encoder()
    if target.write(HEADER) != len(HEADER):
        raise OSError("short header write")
    target.flush()
    while line := source.readline(MAX_LINE + 1):
        if packet := encoder.encode(line):
            if target.write(packet) != len(packet):
                raise OSError("short frame write")
            target.flush()
    if encoder.cut:
        raise ValueError("supply a frame after the segment marker")
