"""Optional bounded pages of exact, ordered confirmation records.

A page starts with the first absolute ordinal and a one-byte state. Later
records have the ordinary chronology's relative delay and four state bits.
Only full pages can be compressed. A u16 stores wire length and the two-bit
encoding flag. The trailing page count follows from total - dropped.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from typing import Self

from . import page_codes
from .chronicle import CAPACITY, Chronicle, _encode, _take
from .intervals import Event
from .rhythm import number

PAGE = page_codes.COUNT
PAGES = 32
MAX_PLAIN = page_codes.WIDTH
FLAG = 1 << 15
DENSE = 1 << 14
FLAGS = DENSE | FLAG


def blocks(data: bytes, size: int) -> Iterator[tuple[int, int, int]]:
    """Return the byte boundaries and event count of each bounded page."""
    if not 0 <= size <= PAGE * PAGES or len(data) > CAPACITY:
        raise ValueError("invalid number of event pages")
    offset = 0
    while size:
        count = min(size, PAGE)
        word = int.from_bytes(data[offset : offset + 2], "little")
        length = word & (DENSE - 1)
        end = offset + 2 + length
        if (
            not 0 < length <= MAX_PLAIN
            or end > len(data)
            or word & FLAGS == FLAGS
            or (count < PAGE and word & FLAGS)
        ):
            raise ValueError("invalid event page")
        yield offset, end, count
        offset = end
        size -= count
    if offset != len(data):
        raise ValueError("trailing event page")


def read_page(page: bytes, *, packed: bool = False) -> bytes:
    word = int.from_bytes(page[:2], "little")
    raw = page[2:]
    if not raw or len(raw) > MAX_PLAIN or len(raw) != (word & (DENSE - 1)) or word & FLAGS == FLAGS:
        raise ValueError("invalid page length or flags")
    if word & DENSE:
        if not packed:
            raise ValueError("packed page in older format")
        content = page_codes.expand(raw)
        if len(raw) >= len(content):
            raise ValueError("invalid packed event length")
        return content
    if not word & FLAG:
        return raw
    reader = zlib.decompressobj(-15)
    try:
        content = reader.decompress(raw, MAX_PLAIN + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed events") from exc
    if (
        reader.unused_data
        or reader.unconsumed_tail
        or not reader.eof
        or not len(raw) < len(content) <= MAX_PLAIN
    ):
        raise ValueError("invalid compressed event length")
    return content


def store_page(data: bytes, count: int, *, packed: bool = False) -> bytes:
    if not 0 < len(data) <= MAX_PLAIN or not 0 < count <= PAGE:
        raise ValueError("invalid event page size")
    if count == PAGE:
        writer = zlib.compressobj(1, zlib.DEFLATED, -15)
        smaller = writer.compress(data) + writer.flush()
        if packed:
            dense = page_codes.compress(data)
            if len(dense) < min(len(smaller), len(data)):
                return (len(dense) | DENSE).to_bytes(2, "little") + dense
        if len(smaller) < len(data):
            return (len(smaller) | FLAG).to_bytes(2, "little") + smaller
    return len(data).to_bytes(2, "little") + data


class Pages(Chronicle):
    __slots__ = ()
    packed = False

    def events(self) -> Iterator[Event]:
        previous = None
        for left, right, count in blocks(self.data, self.size):
            data = read_page(self.data[left:right], packed=self.packed)
            at, offset = _take(data, 0)
            for i in range(count):
                value, offset = _take(data, offset)
                first = bool(value & 8)
                y = value & 7
                if i == 0:
                    if value >= 16 or number(at) < 2:
                        raise ValueError("invalid first page entry")
                else:
                    at = number(at + (value >> 4) + 2)
                if previous is None:
                    if at != self.start or (not self.dropped and not first):
                        raise ValueError("invalid earliest confirmation")
                elif at < previous.at + 2 or (previous.state == y and not first):
                    raise ValueError("invalid change or spacing")
                previous = Event(at, y, first)
                yield previous
            if offset != len(data):
                raise ValueError("extra event in page")

    def push(self, entry: Event) -> Self:
        if (
            type(entry.first) is not bool
            or number(entry.at) < (self.end + 2 if self.data else 2 * (self.total + 1))
            or (not self.total and not entry.first)
        ):
            raise ValueError("invalid event")
        code = (int(entry.first) << 3) | number(entry.state, 7)
        spans = list(blocks(self.data, self.size))
        remain = self.size % PAGE
        payload = self.data
        if spans:
            last = spans[-1][0]
            raw = read_page(self.data[last:], packed=self.packed)
            if not entry.first:
                offset = len(raw) - 1
                while offset and raw[offset - 1] >= 128:
                    offset -= 1
                if raw[offset] & 7 == entry.state:
                    raise ValueError("unchanged state")
        if remain:
            payload = payload[:last]
            content = raw + _encode(((entry.at - self.end - 2) << 4) | code)
        else:
            content = _encode(entry.at) + bytes([code])
        payload += store_page(content, remain + 1, packed=self.packed)
        start = self.start or entry.at
        dropped = self.dropped
        if len(payload) > CAPACITY or self.size + 1 > PAGES * PAGE:
            # A partial page alone always fits. New full pages cannot grow
            # more than the last entry. Evict complete pages until it fits.
            for _, past, count in spans:
                if count != PAGE:
                    raise ValueError("cannot evict a partial page")
                dropped += PAGE
                if len(payload) - past <= CAPACITY:
                    payload = payload[past:]
                    _, right, _ = next(blocks(payload, self.total + 1 - dropped))
                    start, _ = _take(read_page(payload[:right], packed=self.packed), 0)
                    break
        if len(payload) > CAPACITY or self.total + 1 - dropped > PAGES * PAGE:
            raise ValueError("invalid page bound")
        return type(self)(self.total + 1, dropped, start, entry.at, payload)


class PackedPages(Pages):
    """Also consider a page-local codebook and interval order when sealing."""

    __slots__ = ()
    packed = True


class StorageFull(ValueError):
    """A format switch would drop known history."""


def convert(source: Chronicle, *, compact: bool, deflate: bool = False) -> Chronicle:
    """Convert the visible suffix exactly or refuse without writing."""
    if deflate and not compact:
        raise ValueError("deflate needs pages")
    target = Pages if deflate else PackedPages if compact else Chronicle
    if type(source) is target:
        return source
    result = target(source.dropped, source.dropped)
    for event in source.events():
        result = result.push(event)
        if result.dropped != source.dropped:
            raise StorageFull("目標格式容納不了所有可查事件，未更動舊記憶。")
    if result.total != source.total or tuple(result.events()) != tuple(source.events()):
        raise ValueError("轉換後的事件不同，未更動舊記憶。")
    return result
