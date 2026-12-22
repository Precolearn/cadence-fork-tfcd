"""Preserve the existing decoder contract for four-field objects in every order."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

from .artifacts import BIN, HOME, digest
from .decimal_input import DecimalEncoder
from .decimal_input import library as fixed


@lru_cache(maxsize=1)
def library() -> ct.CDLL:
    entries = ("libtfcd_order.so", "bin/tfcd_order.h")
    if (BIN / "order.sha256").read_text("ascii").splitlines() != [
        f"{digest(HOME / name)}  {name}" for name in entries
    ]:
        raise ValueError("field decoder mismatch")
    dll = ct.CDLL(str((HOME / entries[0]).resolve(strict=True)))
    dll.tfcd_order_abi.argtypes = []
    dll.tfcd_order_abi.restype = ct.c_uint64
    if dll.tfcd_order_abi() != 0x544643444B000001:
        raise ValueError("invalid field transport ABI")
    fn = dll.tfcd_order_packet
    # The wrapper delegates number and range checks to tfcd_decimal::parse.
    fn.argtypes = fixed().tfcd_decimal_packet.argtypes
    fn.restype = ct.c_int64
    return dll


class AnyOrderEncoder(DecimalEncoder):
    """Retry simple permutations before full JSON validation."""

    def __init__(self, previous: int = -1):
        super().__init__(previous)
        self._parse = library().tfcd_order_packet
