"""Build complete expected TFCDE001 bytes from the retained numerical observations.

Does not use the Rust libraries, host batch decoder, debouncer, or the journal.
"""

import struct
import zlib
from collections import Counter

import numpy as np


def activity(values):
    # [seconds,25,site,axis] -- evaluate all prefixes, including unused ones.
    z = values.astype("i8", copy=False)
    s = z.cumsum(axis=1)
    q = (z * z).sum(axis=-1).cumsum(axis=1)
    prefix = np.arange(1, 26, dtype="i8")[None, :, None]
    high = prefix * q - (s * s).sum(axis=-1) >= prefix * (25 * 128 * 128)
    masks = (high[:, -1, :] * [1, 2, 4]).sum(axis=1)
    high[:, -1, :] = True
    steps = np.argmax(high, axis=1) + 1
    return masks, steps.sum(axis=-1), (steps < 25).sum(axis=-1)


def generate(values, valid, base, seed):
    mask, work, early = activity(values)
    step = Counter()
    stamp = Counter()
    causes = Counter()
    packets = Counter()
    hit = initial = 0
    t, n, stable, seen = seed
    start = seed
    data = bytearray(b"TFCDE001")
    rows = []
    added = stopped = 0

    def publish(kind):
        nonlocal start, rows, added, stopped
        old, prior, anchor, recent = start
        payload = bytearray(
            struct.pack(
                "<4BQqI2BH2I", kind, len(rows), 0, 12, prior, old, 0, anchor, recent, 0, added, stopped
            )
        )
        packets[len(rows)] += 1
        causes[kind] += 1
        for lag, (at, code) in enumerate(reversed(rows)):
            step[lag] += 1
            stamp[(t - at) // 10**9] += 1
            if code & 32 and at != t:
                raise ValueError("a confirmed change was buffered")
        for at, code in rows:
            payload.extend(struct.pack("<qIB", at, 0, code))
        data.extend(payload)
        data.extend(struct.pack("<I", zlib.crc32(payload)))
        start = (t, n, stable, seen)
        rows = []
        added = stopped = 0

    for tick, m, u, r in zip(valid, mask, work, early, strict=True):
        at = (base + int(tick)) * 10**9 + 960_000_000
        x = int(m)
        new = t == -1 or at != t + 10**9
        confirmed = not new and seen == x and x != stable
        if new:
            initial += 1
            stable = 255
        elif confirmed:
            hit += 1
            stable = x
        seen = x
        n += 1
        t = at
        rows.append((t, x + 16 * int(new) + 32 * int(confirmed)))
        added += int(u)
        stopped += int(r)
        if new or confirmed or len(rows) == 12:
            publish(1 if new else 2 if confirmed else 3)
    publish(4)

    def histogram(c):
        return [list(v) for v in sorted(c.items())]

    return (
        bytes(data),
        start,
        dict(
            seconds=len(values),
            changes=hit,
            segments=initial,
            batches=sum(packets.values()),
            reasons=[causes[j] for j in range(1, 5)],
            sizes=histogram(packets),
            delay=histogram(step),
            wall=histogram(stamp),
            additions=int(work.sum()),
            early=int(early.sum()),
        ),
    )
