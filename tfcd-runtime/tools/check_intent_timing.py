"""Rebuild every intent from previous disagreements and use first passage for the null."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, check
from check_disagreement_route import SPANS

from tfcd.artifacts import digest

PRIOR = ROOT / "research/evidence/disagreement-route.json"
PLAN = ROOT / "research/INTENT_TIMING_PROTOCOL.md"
NAMES = ("own", "order", "model", "half", "other")


def binom(n, k):
    return comb(n, k) if 0 <= k <= n else 0


@lru_cache(maxsize=32768)
def passage(w, n, m):
    check(0 <= w <= n and 0 <= m <= n, "counts")
    base = Q(m * (2 * w - n), max(1, n))
    total = comb(n, w)
    locked = omitted = 0
    for j in range(min(w + 1, n - w, (m + 1) // 2)):
        # First loss below zero at draw 2j+1, after a nonnegative bridge.
        ways = comb(2 * j, j) // (j + 1)
        left = n - 2 * j - 1
        copies = binom(left, w - j)
        locked += ways * copies
        if m > 2 * j + 1:
            net = 2 * binom(left - 1, w - j - 1) - copies
            omitted += ways * net * (m - 2 * j - 1)
    return Q(total - locked, total), base - Q(omitted, total), base


def intention(winner, threshold):
    # Signed score 0..threshold with a remembered direction at interior points.
    value = 0
    previous = 0
    result = bytearray(len(winner))
    for t, x in enumerate(winner):
        result[t] = previous
        if x:
            value = max(0, min(threshold, value + x))
            if value == 0 or value == threshold:
                previous = int(value == threshold)
    return bytes(result)


def ledger(opportunities, mask):
    free = paid = planned = used = early = 0
    for i, (t, v) in enumerate(opportunities, 1):
        if mask[t]:
            planned += 1
            free += v
            if paid >= 0:
                used += 1
                paid += v
                if paid < 0:
                    early = int(i <= 10)
    return [free, paid, planned, used, int(paid == -1), early, free - paid]


def donors(matrix, b, i, w):
    here = matrix[b][i][w]
    return (
        here,
        matrix[(b + 1) % len(matrix)][i][w],
        matrix[b][(i + 1) % 20][w],
        here[310:] + here[:310],
        matrix[b][i][1 - w],
    )


def pair(xs, ys):
    out = [0, 0, 0]
    for x, y in zip(xs, ys, strict=True):
        out[1 + int(x > y) - int(x < y)] += 1
    return out


def summarize(books, targets, baseline, slot):
    own, shift = books[:2]
    paired = [pair(own[:, :, u].ravel().tolist(), shift[:, :, u].ravel().tolist()) for u in (0, 1)]
    history = {}
    for name, table in zip(NAMES, books, strict=True):
        measures = {}
        for u, key in enumerate(("free", "capped")):
            scores = [sum(int(x) for x in p) for p in table[:, :, u]]
            if name == "own":
                check(scores == [row[slot + 2 - 2 * u] for row in baseline["groups"]], "prior scores")
            measures[key] = [sum(scores), min(scores), sum(v < 0 for v in scores)]
        measures["cost"] = [sum(table[:, :, j].ravel().tolist()) for j in range(2, 7)]
        history[name] = measures
    null = [sum(col) for col in zip(*targets, strict=True)]
    success = True
    for key, expected in (("capped", null[1]), ("free", null[2])):
        amount = history["own"][key][0]
        success &= amount > history["order"][key][0] and amount > expected
    return dict(
        history=history,
        paired=paired,
        uniform=[[x.numerator, x.denominator] for x in null],
        value=success,
    )


def rebuild(block, trace, prior):
    n = len(block) // 17000
    data = np.unpackbits(np.frombuffer(block, dtype=np.uint8), bitorder="little").reshape(
        n, 20, 2, 5, 680
    )
    direction = np.zeros((n, 20, 2, 620), dtype="i1")
    worlds = ("fixed", "reversing")
    results = {}
    for w, key in enumerate(worlds):
        a, k, _, _, y = np.moveaxis(data[:, :, w, :, 60:], 2, 0)
        delta = np.where(a != k, 1 - 2 * (k == y), 0)
        direction[:, :, w] = delta
        results[key] = dict(
            errors=[int(np.count_nonzero(a != y)), int(np.count_nonzero((a == k) & (k != y)))]
        )
    for label, limit, slot in (("two", 2, 4), ("last", 1, 5)):
        masks = [
            [[intention(v.tolist(), limit) for v in people] for people in batch] for batch in direction
        ]
        buf = b"".join(v for batch in masks for people in batch for v in people)
        trace.update(
            np.packbits(np.frombuffer(buf, "u1").reshape(-1, 620), bitorder="little", axis=1).tobytes()
        )
        work = np.empty((5, n, 20, 2, 7), "<i2")
        blind = [[], []]
        for b, i, w in np.ndindex(n, 20, 2):
            items = [(t, d) for t, d in enumerate(direction[b, i, w].tolist()) if d]
            for index, mask in enumerate(donors(masks, b, i, w)):
                work[index, b, i, w] = ledger(items, mask)
            m = int(work[0, b, i, w, 2])
            blind[w].append(passage(sum(d > 0 for _, d in items), len(items), m))
        trace.update(work.tobytes())
        for w, key in enumerate(worlds):
            results[key][label] = summarize(work[:, :, :, w], blind[w], prior[key], slot)
    return results


def verify(folder, report):
    parent = json.loads(PRIOR.read_bytes())
    path = folder / "proposals.gz"
    check(
        parent["tape"] == json.loads((folder / "groups.json").read_bytes())
        and digest(path) == parent["tape"]["archive"],
        "inputs",
    )
    trace = hashlib.sha256()
    panels = {}
    with gzip.open(path, "rb") as f:
        for title, size in SPANS:
            block = f.read(17000 * size)
            check(len(block) == 17000 * size, "prefix")
            panels[title] = rebuild(block, trace, parent["panels"][title])
            print(title, size, flush=True)
        check(not f.read(1), "suffix")
    expected = dict(
        schema="tfcd.intent-timing.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        trace=trace.hexdigest(),
        cost=["planned", "used", "stopped", "early", "missed"],
        uniform=["survivors", "capped", "free"],
        panels=panels,
    )
    check(json.loads(report.read_bytes()) == expected, "intent and stopping times")
    print("Verified 412,800 intent routes and 82,560 exact first-passage comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
