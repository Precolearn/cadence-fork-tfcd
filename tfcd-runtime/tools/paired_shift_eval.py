"""Paired evidence for the next decision. Neither labels nor cut times enter the router."""

import itertools
from collections import Counter
from pathlib import Path

from fault_eval import demand

from tfcd.artifacts import digest

ROOT = Path(__file__).resolve().parents[1]
PLAN = "9da4dfba30277721ab7f95c40dbdfb6891e3351980210ea0902cd0a5fd7d2b13"
PARENT = "3be09f290bd3c80ffa439aa9fe131a0a45d35d67d1fe8ad7d05cf2322eedd9d3"
INPUT = "77c95eb50e630a72cfbade61ad2155b6baca8a493e41c748192339f8d1d117b0"
RULES = "HWBCMPT"
WORLDS = ["fixed", "reverse", "stay", "noisy", "stay_noise", "partial", "stay_partial", "masked"]


def verify(path):
    demand(digest(ROOT / "research/PAIRED_SHIFT_PROTOCOL.md") == PLAN, "protocol")
    demand(digest(ROOT / "research/evidence/witness-route.json") == PARENT, "earlier evidence")
    demand(digest(path) == INPUT, "event order")


class Evidence:
    """Use one common power-of-two denominator, including terms not yet started."""

    def __init__(self, horizon):
        self.limit = horizon
        self.den = 1
        self.count = 0
        self.keep = [1, 1]
        self.reset = [1, 1]
        self.mixed = [0, 0]
        self.crossed = [False, False]
        self.blend = [False, False]
        self.signs = []

    def after(self, positive):
        demand(self.count < self.limit, "overrun")
        self.count += 1
        boundary = 200 * self.den
        for side in range(2):
            factor = 3 if side == int(positive) else 1
            self.keep[side] *= factor
            self.reset[side] = max(self.den, self.reset[side]) * factor
            self.mixed[side] = (self.mixed[side] + self.den) * factor
            self.crossed[side] |= self.keep[side] >= boundary
            self.blend[side] |= self.mixed[side] >= (99 * self.limit + self.count) * 2 * self.den
        self.den *= 2
        self.signs = [*self.signs, int(positive)][-3:]

    def preview(self, witness):
        def side(e, level=1):
            return int(e[1] >= level) - int(e[0] >= level)

        recent = 0
        if len(self.signs) == 3 and len(set(self.signs)) == 1:
            recent = 2 * self.signs[0] - 1
        return (
            0,
            witness,
            side(self.crossed),
            side(self.reset, 100 * self.den),
            side(self.blend),
            side(self.keep, 100 * self.den),
            recent,
        )


def route(c, h, forced, reported, mask, use):
    """Return (time, proposal, unrestricted and limited borrowing) before each receipt."""
    ev = Evidence(len(c))
    balances = [0] * len(RULES)
    for i, (a, b, blocked) in enumerate(zip(c, h, forced, strict=True)):
        if a == b or blocked:
            continue
        witness = (2 * use[i] - 1) if mask[i] in (2, 3) else 0
        signs = ev.preview(witness)
        borrow = [int(v == 1) for v in signs]
        paid = [int(v and credit >= 0) for v, credit in zip(borrow, balances, strict=True)]
        yield i, signs, borrow, paid
        demand(reported[i] in (0, 1), "missing binary feedback")
        pos = reported[i] == a
        for j, choice in enumerate(paid):
            if choice:
                balances[j] += 1 if pos else -1
        ev.after(pos)


def small(block):
    n = 16 // block
    counts = Counter()
    for draws in itertools.product((0, 1), repeat=n):
        e = Evidence(16)
        touched = set()
        for flag in draws:
            for _ in range(block):
                e.after(flag)
                for i, v in enumerate(e.preview(0)):
                    if v:
                        touched.add(RULES[i])
                if any(e.blend):
                    touched.add("M")
                if any(e.crossed):
                    touched.add("B")
        counts.update(touched)
    return [1 << n, *[counts[r] for r in "BCMPT"]]


def waiting(length, block, restart):
    # Denominators are powers of two in the observation time, masses in draw time.
    active = Counter({1: 1})
    hits = [0] * (length + 1)
    full = length // block
    for draw in range(full):
        nxt = Counter()
        for k, amount in active.items():
            for factor in (1, 3):
                v = k
                for offset in range(block):
                    t = draw * block + offset
                    if restart:
                        v = max(v, 1 << t)
                    v *= factor
                    if v >= 100 << (t + 1):
                        hits[t + 1] += amount << (full - draw - 1)
                        break
                else:
                    nxt[v] += amount
        active = nxt
    tail = sum(active.values())
    demand(tail + sum(hits) == 1 << full, "probability mass")
    return [1 << full, sum(hits), sum(i * n for i, n in enumerate(hits)) + length * tail]


def null():
    return dict(
        both={str(b): small(b) for b in (1, 2, 4, 8)},
        one={
            f"{n}/{block}/{rule}": waiting(n, block, rule == "C")
            for n in (72, 120)
            for block in (1, 4)
            for rule in "BC"
        },
    )
