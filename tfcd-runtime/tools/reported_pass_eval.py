"""Read-only checks of a binary outcome channel. Inputs are delivered audit bits only."""

import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from fault_eval import demand

from tfcd.artifacts import digest

ROOT = Path(__file__).resolve().parents[1]
PLAN = "77dc617be6821d42a52353cd529cfae7df7adb243b0c57ce73bce945d6f46e5a"
PARENT = "3be09f290bd3c80ffa439aa9fe131a0a45d35d67d1fe8ad7d05cf2322eedd9d3"
INPUT = "77c95eb50e630a72cfbade61ad2155b6baca8a493e41c748192339f8d1d117b0"
RULES = ("N", "D", "J", "S", "P", "U", "I", "F", "T16", "T32")
BASE = 100000


def verify(path):
    demand(digest(ROOT / "research/REPORTED_PASS_PROTOCOL.md") == PLAN, "plan")
    demand(digest(ROOT / "research/evidence/witness-route.json") == PARENT, "source")
    demand(digest(path) == INPUT, "events")


def limits(p, rho):
    demand(p in (1, 5) and rho in (0, 3, 6, 10), "audit law")
    return 1000 * p, 10 * p * p + rho * p * (100 - p)


@lru_cache(maxsize=8192)
def alarm(n, events, risk):
    """Index in the included subsequence, not the original clock. No observation after a hit."""
    demand(0 < len(events) + 1 <= n + 1 and 0 < risk < BASE, "invalid mixture")
    mark = 1 + BASE // risk
    value = 0
    for j, b in enumerate(events):
        value += 1 << j
        if b:
            value *= mark
            if value >= (99 * n + j + 1) << (j + 1):
                return j
    return -1


def triplets(bits, r):
    """Bit 2 means R+, bit 1 A-, bit 0 B-. Return first weak triplet and undefined count."""
    xy = xz = yz = zeros = 0
    first = -1
    for i, k in enumerate(bits):
        u, v, w = AGREE[k]
        xy += u
        xz += v
        yz += w
        if i >= r:
            u, v, w = AGREE[bits[i - r]]
            xy -= u
            xz -= v
            yz -= w
        if i >= r - 1:
            zeros += yz == 0
            if first < 0 and 25 * abs(xy * xz) < 16 * abs(yz) * r:
                first = i
    return first, zeros


AGREE = tuple(
    (
        1 if bool(k & 4) != bool(k & 2) else -1,
        1 if bool(k & 4) != bool(k & 1) else -1,
        1 if bool(k & 2) == bool(k & 1) else -1,
    )
    for k in range(8)
)


def alerts(p, rho, block, n, bits):
    demand(block in (1, 4) and 0 < len(bits) <= n and max(bits) <= 7, "audit sequence")
    single, pair = limits(p, rho)
    a = []
    ab = []
    plus = []
    fresh = []
    for j, b in enumerate(bits):
        if b & 2:
            a.append(j)
        if b & 3 == 3:
            ab.append(j)
        if b & 4:
            plus.append(j)
            if j % block == 0:
                fresh.append(j)
    one = bytes((bits[i] >> 1) & 1 for i in plus)
    both = bytes(bits[i] == 7 for i in plus)

    def pre(seq, events, limit):
        k = alarm(n, events, limit)
        return -1 if k < 0 else seq[k]

    rows = [
        pre(a, bytes(bits[i] >> 2 for i in a), single),
        pre(ab, bytes(bits[i] >> 2 for i in ab), pair),
        alarm(n, bytes(b == 7 for b in bits), pair),
        pre(plus, one, single),
        pre(plus, both, pair),
        pre(plus, both, single),
        pre(plus, both, 10 * p * p),
        pre(fresh, bytes(bits[i] == 7 for i in fresh), pair),
    ]
    zero = []
    for w in (16, 32):
        ix, z = triplets(bits, w)
        rows.append(ix)
        zero.append(z)
    return rows, [len(a), len(ab), len(plus), len(fresh), sum(one), sum(both), *zero]


def all_bad(n, rate, block, thin):
    """Mass of first crossings when all actual answers are correct. At most 16 steps."""
    demand(n <= 16 and n % block == 0 and block > 0 and 0 < rate < BASE, "finite control")
    active = Counter({0: 1})
    hit = 0
    scale = 1
    used = 0
    for _ in range(n // block):
        next_states = Counter()
        hit *= BASE
        for previous, mass in active.items():
            for flag, mult in ((0, BASE - rate), (1, rate)):
                z = previous
                k = used
                for _ in range(1 if thin else block):
                    z = (z + (1 << k)) * (1 + flag * (BASE // rate))
                    k += 1
                    if z >= (99 * n + k) << k:
                        hit += mass * mult
                        break
                else:
                    next_states[z] += mass * mult
        active = next_states
        scale *= BASE
        used += 1 if thin else block
        demand(hit + sum(active.values()) == scale, "path mass")
    return hit


def bad_condition(n, rate, block):
    """Every included negative is a hit when all answers were correct."""
    k = 0
    while k < n and alarm(n, bytes([1]) * k, rate) < 0:
        k += 1
    if alarm(n, bytes([1]) * k, rate) < 0:
        return 0
    draws = n // block
    return sum(
        math.comb(draws, i) * rate**i * (BASE - rate) ** (draws - i)
        for i in range((k + block - 1) // block, draws + 1)
    )


def exact():
    table = {}
    for p in (1, 5):
        for rho in (0, 3, 6, 10):
            a, q = limits(p, rho)
            for n in (16, 32, 120):
                for block in (1, 4):
                    masses = [
                        BASE ** (n // block),
                        bad_condition(n, a, block),
                        bad_condition(n, q, block),
                    ]
                    if n == 16:
                        masses.extend(all_bad(n, q, block, thin) for thin in (False, True))
                    table[f"{p}/{rho}/{n}/{block}"] = masses
    return table
