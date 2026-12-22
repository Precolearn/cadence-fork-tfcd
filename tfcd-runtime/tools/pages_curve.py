"""Budget and retention at every event. Use an independent integer writer."""

import heapq
import zlib
from collections import Counter, deque

from tfcd.chronicle import CAPACITY, Chronicle
from tfcd.intervals import Event
from tfcd.pages import PAGE, PAGES, PackedPages, Pages
from tfcd.trace import ensure


def ref_events(stream):
    stable = recent = None
    for i, x in enumerate(stream, 1):
        if x >= 16:
            stable = recent = None
            x -= 16
        if x == 8:
            stable = recent = None
            continue
        ensure(0 <= x < 8, "invalid observation")
        if recent == x and stable != x:
            yield Event(i, x, stable is None)
            stable = x
        recent = x


def integer(n):
    # Independent construction by fixed bit positions.
    groups = max(1, (n.bit_length() + 6) // 7)
    return bytes(((n >> (7 * j)) & 127) + 128 * (j < groups - 1) for j in range(groups))


def bytes_for(p, prev):
    tag = p.state + int(p.first) * 8
    if prev is None:
        return integer(p.at) + bytes([tag])
    return integer(16 * (p.at - prev.at - 2) + tag)


def separate_cost(tags, gaps, first):
    # Each merge increases the path length of every leaf in its two trees.
    # Only weights are needed. No code words are constructed.
    q = list(Counter(tags).values())
    heapq.heapify(q)
    bits = len(tags) if len(q) == 1 else 0
    while len(q) > 1:
        merged = heapq.heappop(q) + heapq.heappop(q)
        bits += merged
        heapq.heappush(q, merged)
    bits += min(sum(2 * ((gap >> k) + 1).bit_length() - 1 + k for gap in gaps) for k in range(11))
    return len(integer(first)) + 9 + (bits + 7) // 8


class Expected:
    def __init__(self, packed):
        self.enabled = packed
        self.dense = 0
        self.tags = []
        self.gaps = []
        self.start = 0
        self.page = bytearray()
        self.full = deque()
        self.used = self.count = self.lost = 0
        self.source = deque()
        self.variable = self.forgot = 0
        self.prev = None
        self.savings = 0
        self.packed = self.plain = 0

    def ingest(self, entry):
        # For the row format the first event always costs one byte.
        if self.prev is not None:
            n = len(bytes_for(entry, self.prev))
            self.source.append(n)
            self.variable += n
        while self.variable + 1 > CAPACITY:
            self.variable -= self.source.popleft()
            self.forgot += 1
        if self.page:
            self.gaps.append(entry.at - self.prev.at - 2)
        else:
            self.start = entry.at
        self.tags.append(entry.state + int(entry.first) * 8)
        self.page += bytes_for(entry, self.prev if self.page else None)
        self.count += 1
        self.prev = entry
        if self.count % PAGE == 0:
            encoded = zlib.compress(bytes(self.page), level=1, wbits=-15)
            best = min(len(encoded), len(self.page))
            alternative = separate_cost(self.tags, self.gaps, self.start) if self.enabled else best
            if alternative < best:
                self.dense += 1
                best = alternative
            elif best < len(self.page):
                self.packed += 1
            else:
                self.plain += 1
            self.tags.clear()
            self.gaps.clear()
            self.savings += len(self.page) - best
            self.full.append(2 + best)
            self.used += 2 + best
            self.page.clear()
        while self.size() > CAPACITY or self.count - self.lost > PAGE * PAGES:
            self.used -= self.full.popleft()
            self.lost += PAGE

    def size(self):
        return self.used + (len(self.page) + 2 if self.page else 0)


def compare_stream(events, name, *, packed=False):
    active = PackedPages() if packed else Pages()
    legacy = Chronicle()
    model = Expected(packed)
    all_events = []
    relation = Counter()
    evictions = maximum = extra = longest = run = 0
    span = first_lost = 0
    min_gain = max_gain = None
    sizes = [0, 0]
    for i, entry in enumerate(events, 1):
        all_events.append(entry)
        before = active.dropped
        active = active.push(entry)
        legacy = legacy.push(entry)
        model.ingest(entry)
        ensure(
            active.total == legacy.total == i
            and active.dropped == model.lost
            and legacy.dropped == model.forgot
            and len(active.data) == model.size() <= CAPACITY
            and len(legacy.data) == model.variable + 1 <= CAPACITY
            and active.start == all_events[model.lost].at
            and legacy.start == all_events[model.forgot].at
            and active.end == legacy.end == entry.at,
            "retention disagrees with independent byte count",
        )
        if before != model.lost or i % PAGE == 0:
            ensure(
                list(active.events()) == all_events[model.lost :]
                and list(legacy.events()) == all_events[model.forgot :],
                "retained suffix differs",
            )
        if before != model.lost:
            first_lost = first_lost or i
            evictions += 1
            maximum = max(maximum, model.lost - before)
            # Count the positive deficit immediately following every discard.
            extra += max(0, model.lost - model.forgot)
        gain = active.size - legacy.size
        min_gain = gain if min_gain is None else min(min_gain, gain)
        max_gain = gain if max_gain is None else max(max_gain, gain)
        relation["better" if gain > 0 else "worse" if gain < 0 else "tie"] += 1
        run = 0 if gain >= 0 else run + 1
        longest = max(longest, run)
        sizes[0] += len(legacy.data)
        sizes[1] += len(active.data)
        span += gain
    ensure(
        list(active.events()) == all_events[model.lost :]
        and list(legacy.events()) == all_events[model.forgot :],
        "inexact at end",
    )
    return dict(
        name=name,
        events=active.total,
        kept=[legacy.size, active.size],
        bytes=[len(legacy.data), len(active.data)],
        byte_sum=sizes,
        starts=[legacy.start, active.start],
        end=active.end,
        better=relation["better"],
        tie=relation["tie"],
        worse=relation["worse"],
        difference_sum=span,
        worst=min_gain,
        best=max_gain,
        longest_deficit=longest,
        first_drop=first_lost,
        evictions=evictions,
        largest=maximum,
        deficit_sum_at_drops=extra,
        compression=[model.packed, model.dense, model.plain, model.savings],
    )


def synthesized():
    # No application randomness. Code, ordinal and gap are fixed by index.
    import random

    yield "short", [Event(2 * i, (i - 1) % 2, i == 1) for i in range(1, 17001)]
    rng = random.Random(2409)
    now = 0
    long = []
    for _ in range(8400):
        now += rng.randrange(2, 1 << 46)
        long.append(Event(now, rng.randrange(8), True))
    yield "wide", long
    rng = random.Random(3571)
    now = 0
    rows = []
    for _ in range(18000):
        now += rng.randrange(2, 10)
        rows.append(Event(now, rng.randrange(8), bool(rng.getrandbits(1)) or not rows))
        if len(rows) > 1 and rows[-1].state == rows[-2].state:
            rows[-1] = rows[-1]._replace(first=True)
    yield "mixed", rows
