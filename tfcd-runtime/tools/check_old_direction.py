"""Verify old and new costs as bit sets of every attainable pair, including both orientations."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_cohort_alarm import controls, packet, read
from check_context_lock import ROOT, check

from tfcd.artifacts import digest

BOUNDS = [0, 1, 2, 4, 6, 8, 12]


def attainable(items, cap, scale):
    stride = 1 + sum(len(z[1]) for z in items)
    table = [1] + [0] * cap
    for x, y in items:
        shifts = set()
        for change in (0, 1):
            if scale == "all" and change == 0:
                continue
            for sign in (0, 1):
                if scale == "distance":
                    for reference in (0, 1):
                        delta = stride * len(x) * int(sign != reference) + len(y) * int(
                            (sign ^ change) != (reference ^ 1)
                        )
                        shifts.add((change, delta))
                else:
                    delta = stride * sum(int(bit != sign) for bit in x) + sum(
                        int(bit != (sign ^ change)) for bit in y
                    )
                    shifts.add((change if scale != "all" else 0, delta))
        current = [0] * (cap + 1)
        for used, d in shifts:
            for i in range(used, cap + 1):
                current[i] |= table[i - used] << d
        table = current
    mask = 0
    for v in table:
        mask |= v
    least = 10**6
    minima = []
    running = stride
    for i in range(max(25, sum(len(z[0]) for z in items) + 1)):
        row = mask & ((1 << stride) - 1)
        mask >>= stride
        if row:
            best = (row & -row).bit_length() - 1
            least = min(least, i + best)
            running = min(running, best)
        minima.append(-1 if running == stride else running)
    check(not mask and least < 10**6, "support")
    return least, minima[:25:2] if scale == "distance" else minima[:13]


def pair_costs(items, m):
    base, old = attainable(items, 0, "all")
    another, alt = attainable(items, m, "partial")
    d, low = attainable(items, m, "distance")
    return [base, another, d, old, alt, low]


def summarize(rows, column):
    data = [r[3 + column] for r in rows]

    def summary(i, j):
        count = [0] * 7
        for g, p, d, f, h, separation in data:
            if j is None:
                a, b, c = g <= i, p <= i, d >= 2 * i + 1
            else:
                a = f[i] != -1 and f[i] <= j
                b = h[i] != -1 and h[i] <= j
                c = separation[i] == -1 or (separation[i] + 1) // 2 > j
                count[6] += int(c and 2 * (i + j) >= d)
            count[0] += int(c)
            count[1 + int(not b) + 2 * int(not a)] += 1
            count[5] += int(a and c)
        check(sum(count[1:5]) == len(data), "counts")
        return count

    return dict(
        pooled=[summary(i, None) for i in BOUNDS],
        split=[[summary(i, j) for j in range(13)] for i in range(13)],
        possible=sum(int(v[1] > v[0]) for v in data),
    )


def verify(har, report):
    groups = read(har)
    panels = {}
    for side, tag in enumerate(("train", "test")):
        rows = []
        n = (21, 9)[side]
        for seed in (2026122601, 2026122701, 2026122801):
            for i in range(20):
                cuts, packs = packet(groups, seed + i)
                x, y, p, order = packs[side]
                guess = controls(packs[1 - side], x)[0]
                mask = np.searchsorted(cuts, np.arange(24, 680), side="right") % 2
                error = guess != (y[24:] ^ mask)
                enabled = int(error[:36].sum() <= 12 and 3 <= guess[:36].sum() <= 33)
                check(len(order) == n, "population")
                for t in cuts:

                    def digits(start, end, owners=p, observations=error, ids=order):
                        z = observations[start - 24 : end - 24]
                        return [z[owners[start:end] == person].astype(int).tolist() for person in ids]

                    items = list(zip(digits(t - 36, t), digits(t, t + 42), strict=True))
                    overlap = sum(bool(a) and bool(b) for a, b in items)
                    row = [t, enabled, overlap, pair_costs(items, n // 2), pair_costs(items, n - 1)]
                    check(row == report["panels"][tag]["rows"][len(rows)], tag + str(len(rows)))
                    rows.append(row)
        exposure = sorted([sum(1 for a in range(36) if a % n == p) for p in range(n)])
        cap = [sum(exposure[: n - m]) for m in (n // 2, n - 1)]
        panels[tag] = dict(rows=rows, ceiling=cap, summary=[summarize(rows, j) for j in (0, 1)])
        print(tag, len(rows), "windows", flush=True)
    check(
        report
        == dict(
            schema="tfcd.old-direction.v1",
            protocol=digest(ROOT / "research/OLD_DIRECTION_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/scope-window.json"),
            har=digest(har),
            panels=panels,
            budgets=BOUNDS,
            columns=["separate", "both", "all", "partial", "neither", "usable", "additional"],
        ),
        "whole report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    verify(a.har, json.loads(a.result.read_bytes()))
    print("Verified every reachability boundary for disjoint and pooled budgets.")
