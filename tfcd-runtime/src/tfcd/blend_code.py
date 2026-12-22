"""Lossless coding of confirmed changes and boundaries, excluding clock and sensor data."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from struct import Struct

from .blend import SPACE, Blend, Vector

HEADER = Struct(">II")
Symbol = tuple[int, bool]


def table(mass: Vector) -> tuple[str, ...]:
    queue = [(amount, i, [i]) for i, amount in enumerate(mass) if amount]
    if len(queue) != SPACE - 1:
        raise ValueError("seven successors required")
    heapq.heapify(queue)
    paths = [""] * SPACE
    while len(queue) > 1:
        a, left, lo = heapq.heappop(queue)
        b, right, hi = heapq.heappop(queue)
        for k in lo:
            paths[k] = "0" + paths[k]
        for k in hi:
            paths[k] = "1" + paths[k]
        heapq.heappush(queue, (a + b, min(left, right), lo + hi))
    return tuple(paths)


def pack(parts: list[str]) -> tuple[int, bytes]:
    s = "".join(parts)
    n = len(s)
    s += "0" * ((-n) % 8)
    return n, bytes(int(s[i : i + 8], 2) for i in range(0, n, 8))


def unpack(blob: bytes, size: int) -> str:
    if len(blob) != (size + 7) // 8:
        raise ValueError("wrong stream length")
    s = "".join(f"{b:08b}" for b in blob)
    if "1" in s[size:]:
        raise ValueError("nonzero padding")
    return s[:size]


def encode(events: Iterable[Symbol], *, fixed: bool = False) -> bytes:
    memory = Blend()
    cuts: list[str] = []
    tokens = []
    for value, start in events:
        if not cuts and not start:
            raise ValueError("missing initial boundary")
        forecast = memory.push(value, start=start)
        cuts.append("1" if start else "0")
        tokens.append(f"{value:03b}" if fixed or forecast is None else table(forecast.mass)[value])
    count, flags = pack(cuts)
    size, data = pack(tokens)
    if count >= 2**32 or size >= 2**32:
        raise ValueError("archive one file at a time")
    return HEADER.pack(count, size) + flags + data


def decode(blob: bytes, *, fixed: bool = False) -> tuple[Symbol, ...]:
    if not isinstance(blob, bytes) or len(blob) < HEADER.size:
        raise ValueError("missing packet header")
    count, size = HEADER.unpack_from(blob)
    split = HEADER.size + (count + 7) // 8
    if (
        size < count
        or size > 6 * count
        or (fixed and size != 3 * count)
        or split + (size + 7) // 8 != len(blob)
    ):
        raise ValueError("impossible order stream size")
    cuts = unpack(blob[HEADER.size : split], count)
    data = unpack(blob[split:], size)
    if cuts.startswith("0"):
        raise ValueError("missing segment start")
    memory = Blend()
    output = []
    i = 0
    for flag in cuts:
        start = flag == "1"
        if fixed or start:
            if i + 3 > size:
                raise ValueError("truncated order")
            y = int(data[i : i + 3], 2)
            i += 3
        else:
            codes = table(memory.predict().mass)
            for symbol, code in enumerate(codes):
                if code and data.startswith(code, i):
                    y = symbol
                    i += len(code)
                    break
            else:
                raise ValueError("missing successor")
        memory.push(y, start=start)
        output.append((y, start))
    if i != size:
        raise ValueError("trailing order data")
    return tuple(output)
