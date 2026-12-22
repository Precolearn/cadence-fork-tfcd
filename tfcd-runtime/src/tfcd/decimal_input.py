"""Recognize simple decimal records in one pass, retaining the strict general decoder."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

from .artifacts import BIN, HOME, digest
from .imu import RECORD, Encoder
from .motion_stream import MAX_LINE


@lru_cache(maxsize=1)
def library() -> ct.CDLL:
    entries = ("libtfcd_decimal.so", "bin/tfcd_decimal.h")
    if (BIN / "decimal.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / name)}  {name}" for name in entries
    ]:
        raise ValueError("decimal decoder mismatch")
    dll = ct.CDLL(str((HOME / entries[0]).resolve(strict=True)))
    dll.tfcd_decimal_abi.argtypes = []
    dll.tfcd_decimal_abi.restype = ct.c_uint64
    if dll.tfcd_decimal_abi() != 0x544643444A000001 or MAX_LINE != 2048 or RECORD.size != 28:
        raise ValueError("invalid decimal transport ABI")
    fn = dll.tfcd_decimal_packet
    fn.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_int64, ct.c_uint32, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int64
    return dll


class DecimalEncoder(Encoder):
    """An instance belongs to one ordered sender. Fallback sees the original bytes."""

    def __init__(self, previous: int = -1):
        super().__init__(previous)
        self._out = ct.create_string_buffer(28)
        self._parse = library().tfcd_decimal_packet
        self.recognized = 0
        self.fallback = 0

    def encode(self, raw: bytes) -> bytes:
        if type(raw) is not bytes:
            raise ValueError("expected immutable sensor line")
        stamp = self._parse(raw, len(raw), self.last, self.cut, self._out, 28)
        if stamp < 0:
            packet = super().encode(raw)
            self.fallback += 1
            return packet
        self.last = stamp
        self.cut = False
        self.recognized += 1
        return self._out.raw
