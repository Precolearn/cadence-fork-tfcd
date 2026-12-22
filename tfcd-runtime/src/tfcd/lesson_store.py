"""A bounded, deterministic snapshot of sufficient statistics, without scenes."""

from __future__ import annotations

from struct import Struct, error
from zlib import crc32

from .motor_phrases import MAX_EXTRA, Phrase, angle
from .scene_rules import Clues, LessonBook
from .tiles import RIGHT, UNKNOWN

MAGIC = b"TLB1"
HEADER = Struct("<4sI4I4BBH")
WORD = Struct("<BIBB4I2IBBB")
SPLIT = Struct("BBB")
CHECK = Struct("<I")
CAPACITY = HEADER.size + CHECK.size + UNKNOWN * (WORD.size + (MAX_EXTRA + 1) * (SPLIT.size + MAX_EXTRA))


def pack(book: LessonBook) -> bytes:
    data = bytearray(
        HEADER.pack(MAGIC, book.lessons, *book.paths, *book.costs, book.reversal, len(book.clues))
    )
    for key, c in sorted(book.clues.items()):
        data.extend(
            WORD.pack(
                key,
                c.seen,
                c.forms,
                c.hues,
                *c.ranks,
                c.low,
                c.high,
                c.routes,
                c.contacts,
                len(c.phrases),
            )
        )
        for p in sorted(c.phrases):
            data.extend(SPLIT.pack(len(p.enter), len(p.approach), p.rest))
            data.extend(p.enter)
            data.extend(p.approach)
    data.extend(CHECK.pack(crc32(data)))
    return bytes(data)


def restore(blob: bytes) -> LessonBook:
    if (
        type(blob) is not bytes
        or not HEADER.size + 4 <= len(blob) <= CAPACITY
        or CHECK.unpack_from(blob, len(blob) - 4)[0] != crc32(blob[:-4])
    ):
        raise ValueError("damaged lesson book")
    try:
        book = decode(blob[:-4])
        if pack(book) != blob:
            raise ValueError("noncanonical lesson book")
    except error as exc:
        raise ValueError("truncated lesson book") from exc
    return book


def decode(payload: bytes) -> LessonBook:
    head = HEADER.unpack_from(payload)
    magic, lessons = head[:2]
    paths = list(head[2:6])
    costs = list(head[6:10])
    reversal, n = head[10:]
    if (
        magic != MAGIC
        or n > UNKNOWN
        or bool(n) != bool(lessons)
        or any(x > lessons for x in paths)
        or sum(paths) < lessons
        or reversal > 3
        or (not lessons and (reversal or any(costs)))
    ):
        raise ValueError("invalid lesson header")
    index = HEADER.size
    entries: dict[int, Clues] = {}
    for _ in range(n):
        row = WORD.unpack_from(payload, index)
        index += WORD.size
        token, seen, forms, hues = row[:4]
        ranks = list(row[4:8])
        low, high, routes, contacts, count = row[8:]
        if (
            token >= UNKNOWN
            or token in entries
            or not 0 < seen <= lessons
            or sum(ranks) != seen
            or forms > 7
            or forms.bit_count() > 1
            or hues > 15
            or hues.bit_count() > 1
            or low + high > seen
            or low > seen - ranks[3]
            or high > seen - ranks[0]
            or routes > 15
            or contacts > 7
            or count > MAX_EXTRA + 1
        ):
            raise ValueError("invalid word statistics")
        phrases = set()
        for _ in range(count):
            left, right, rest = SPLIT.unpack_from(payload, index)
            index += SPLIT.size
            a = payload[index : index + left]
            b = payload[index + left : index + left + right]
            index += left + right
            if (
                index > len(payload)
                or left + right > MAX_EXTRA
                or rest > MAX_EXTRA
                or any(t > RIGHT for t in a + b)
                or angle(a)
                or angle(b)
            ):
                raise ValueError("invalid motor phrase")
            phrases.add(Phrase(a, b, rest))
        entries[token] = Clues(seen, forms, hues, ranks, low, high, routes, contacts, frozenset(phrases))
    if index != len(payload) or sum(c.seen for c in entries.values()) < lessons:
        raise ValueError("inconsistent history")
    return LessonBook(lessons, entries, costs, paths, reversal)
