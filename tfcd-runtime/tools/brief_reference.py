"""Independent encoder for complete aligned seconds from public recording arrays."""

import struct
import zlib

from edge_reference import activity


def generate(values, valid, base, seed):
    masks, work, early = activity(values)
    packet = bytearray(b"TFCDB001")
    count = changes = segments = 0
    t, total, stable, seen = seed

    def emit(record):
        prior = struct.pack("<QqBB", total, t, stable, seen)
        packet.extend(record)
        packet.extend(struct.pack("<I", zlib.crc32(record, zlib.crc32(prior))))

    for idx, y, a, e in zip(valid, masks, work, early, strict=True):
        stamp = (base + int(idx)) * 10**9 + 960_000_000
        m = int(y)
        first = t < 0 or stamp - t != 10**9
        changed = not first and seen == m and stable != m
        low = m + 8 * first + 16 * changed + 32 * int(e) + (int(a) % 2) * 128
        high = int(a) // 2 + 128 * first
        body = bytes((low, high))
        if first:
            body += struct.pack("<q", stamp)
        emit(body)
        if first:
            stable = 255
            segments += 1
        elif changed:
            stable = m
            changes += 1
        seen = m
        t = stamp
        total += 1
        count += 1
    emit(b"\xff\xff" + bytes(13))
    return (
        bytes(packet),
        (t, total, stable, seen),
        dict(
            changes=changes,
            segments=segments,
            short=count - segments,
            absolute=segments,
            additions=int(work.sum()),
            early=int(early.sum()),
        ),
    )
