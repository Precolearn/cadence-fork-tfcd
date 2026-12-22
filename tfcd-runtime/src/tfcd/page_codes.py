"""A full event page as canonical Huffman tags and order-k exponential Golomb delays.

Input and output are the same bounded page of ordinary event integers.
No cross-page dictionary and no fitted dataset constants.
"""

from __future__ import annotations

import heapq

from .chronicle import _encode, _take
from .rhythm import MAX, number

SYMBOLS = 16
COUNT = 256
WIDTH = 10 * COUNT
ORDERS = range(11)


def lengths(tags: list[int]) -> list[int]:
    counts = [0] * SYMBOLS
    for tag in tags:
        counts[tag] += 1
    q: list[tuple[int, tuple[int, ...]]] = [(n, (s,)) for s, n in enumerate(counts) if n]
    heapq.heapify(q)
    size = [0] * SYMBOLS
    if len(q) == 1:
        size[q[0][1][0]] = 1
    while len(q) > 1:
        a, first = heapq.heappop(q)
        b, second = heapq.heappop(q)
        pair = first + second
        for s in pair:
            size[s] += 1
        heapq.heappush(q, (a + b, pair))
    return size


def tree(widths: list[int]) -> dict[int, int]:
    codes = {}
    value = prev = 0
    for length, tag in sorted((n, i) for i, n in enumerate(widths) if n):
        value <<= length - prev
        if value >= 1 << length:
            raise ValueError("overlapping tag codes")
        codes[tag] = value
        value += 1
        prev = length
    if not codes or (len(codes) == 1 and prev != 1) or (len(codes) > 1 and value != 1 << prev):
        raise ValueError("unfinished tag tree")
    return codes


def order(delays: list[int]) -> int:
    # The number of units in the shifted suffix determines the total.
    return min(ORDERS, key=lambda k: sum(2 * ((d >> k) + 1).bit_length() - 1 + k for d in delays))


def compress(raw: bytes) -> bytes:
    if not 0 < len(raw) <= WIDTH:
        raise ValueError("full page required")
    start, pos = _take(raw, 0)
    if number(start) < 2:
        raise ValueError("invalid first confirmation")
    tags = []
    delays = []
    for i in range(COUNT):
        entry, pos = _take(raw, pos)
        if not i and entry > 15:
            raise ValueError("unexpected leading delay")
        tags.append(entry & 15)
        if i:
            delays.append(number(entry >> 4))
    if pos != len(raw):
        raise ValueError("extra event in source page")
    k = order(delays)
    size = lengths(tags)
    codes = tree(size)
    result = bytearray(_encode(start))
    result.append(k)
    result.extend((size[j] << 4) | size[j + 1] for j in range(0, SYMBOLS, 2))
    bits = n = 0
    for i, s in enumerate(tags):
        if i:
            v = delays[i - 1] + (1 << k)
            width = 2 * v.bit_length() - 1 - k
            bits = (bits << width) | v
            n += width
        bits = (bits << size[s]) | codes[s]
        n += size[s]
        while n >= 8:
            n -= 8
            result.append((bits >> n) & 255)
        bits &= (1 << n) - 1
    if n:
        result.append(bits << (8 - n))
    return bytes(result)


def expand(payload: bytes) -> bytes:
    if not 0 < len(payload) <= WIDTH:
        raise ValueError("invalid encoded page size")
    first, at = _take(payload, 0)
    if number(first) < 2 or len(payload) < at + 10:
        raise ValueError("short page header")
    k = payload[at]
    if k not in ORDERS:
        raise ValueError("invalid interval order")
    widths = [n for v in payload[at + 1 : at + 9] for n in (v >> 4, v & 15)]
    codes = tree(widths)
    table = {(widths[s], c): s for s, c in codes.items()}
    data = int.from_bytes(payload[at + 9 :], "big")
    left = (len(payload) - at - 9) * 8

    def take(n: int) -> int:
        nonlocal left
        if n > left:
            raise ValueError("truncated event page")
        left -= n
        return (data >> left) & ((1 << n) - 1)

    raw = bytearray(_encode(first))
    tags = []
    delays = []
    position = first
    for index in range(COUNT):
        d = 0
        if index:
            power = k
            while not take(1):
                power += 1
                if power > 63:
                    raise ValueError("unbounded delay")
            d = (1 << power) + take(power) - (1 << k)
            position += d + 2
            if position > MAX:
                raise ValueError("time outside supported range")
            delays.append(d)
        key = 0
        for n in range(1, 16):
            key = key * 2 + take(1)
            if (n, key) in table:
                tag = table[n, key]
                break
        else:
            raise ValueError("invalid tag code")
        tags.append(tag)
        raw.extend(_encode((d << 4) | tag))
    if left >= 8 or take(left) != 0 or widths != lengths(tags) or k != order(delays) or len(raw) > WIDTH:
        raise ValueError("noncanonical event payload")
    return bytes(raw)
