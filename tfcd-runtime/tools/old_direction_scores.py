"""Scope evidence with an unknown old polarity per person, pooled or separate error budgets."""

import argparse
import json
from pathlib import Path

import numpy as np
from cohort_alarm_scores import GROUPS, SEEDS, draw, population, variants
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "bc9867cec8e2cf14a3128d6bd54ebf02ea68623e0b3f365658f06b09d5950381"
PARENT = "35e07149ac8b10c8b2eacb9d42fa974e5b16b9500e7fa5426c24b631629361b4"
BOUNDS = (0, 1, 2, 4, 6, 8, 12)


def ceiling(n, m, old=36, new=42):
    level, extra = divmod(min(old, new), n)
    return level * (n - m) + max(0, extra - m)


def frontier(parts, limit, old):
    """Best new cost under every old ceiling and at most limit exceptions."""
    cost = np.zeros((limit + 1, old + 1), np.int16)
    for choices in parts:
        updated = np.full_like(cost, 1024)
        for used, before, after in choices:
            if used > limit or before > old:
                continue
            view = updated[used:, before:]
            np.minimum(view, cost[: limit + 1 - used, : old + 1 - before] + after, out=view)
        cost = updated
    return cost[-1]


def audit(rows, m):
    demand(0 <= m < len(rows), "partial size")
    cost_flip = cost_same = 0
    savings = []
    distance = []
    all_parts = []
    partial = []
    pairs = []
    for a, c, u, v in rows:
        demand(0 <= u <= a and 0 <= v <= c, "binary counts")
        same = min(u + v, a + c - u - v)
        flip = min(u + c - v, a - u + v)
        cost_flip += flip
        cost_same += same
        savings.append(max(0, same - flip))
        distance.append(min(a, c))
        all_parts.append([(0, u, c - v), (0, a - u, v)])
        partial.append([(0, u, v), (0, a - u, c - v), (1, u, c - v), (1, a - u, v)])
        pairs.append([(0, a, 0), (0, 0, c), (1, 0, 0)])
    keep = len(rows) - m
    d = sum(sorted(distance)[:keep])
    p = cost_same - sum(sorted(savings, reverse=True)[:m])

    def limits(items, k, step=1):
        f = frontier(items, k, 12 * step)[::step]
        return [int(x) if x < 1024 else -1 for x in f]

    return [cost_flip, p, d, limits(all_parts, 0), limits(partial, m), limits(pairs, m, 2)]


def check_cells(rows, index):
    data = [r[3 + index] for r in rows]

    def grade(front, back):
        sep = both = only = part = none = usable = extra = 0
        for g, p, d, f, j, k in data:
            if back is None:
                a, b, s = g <= front, p <= front, d > 2 * front
            else:
                a = 0 <= f[front] <= back
                b = 0 <= j[front] <= back
                s = k[front] < 0 or k[front] > 2 * back
                demand(s or d <= 2 * (front + back), "budget inclusion")
                extra += int(s and d <= 2 * (front + back))
            demand(not (s and a and b), "separation")
            sep += s
            both += a and b
            only += a and not b
            part += not a and b
            none += not a and not b
            usable += s and a and not b
        return [sep, both, only, part, none, usable, extra]

    return dict(
        pooled=[grade(b, None) for b in BOUNDS],
        split=[[grade(i, j) for j in range(13)] for i in range(13)],
        possible=sum(v[0] < v[1] for v in data),
    )


def measure(owners, truth, advice, order, t, k):
    rows = []
    for who in sorted(order):

        def side(begin, end, reverse, who=who):
            at = [j for j in range(begin, end) if owners[j] == who]
            return len(at), sum(int(advice[j - 24] != (int(truth[j]) ^ reverse)) for j in at)

        a, u = side(t - 36, t, k % 2)
        c, v = side(t, t + 42, 1 - k % 2)
        rows.append((a, c, u, v))
    demand(sum(q[0] for q in rows) == 36 and sum(q[1] for q in rows) == 42, "exposure")
    return rows


def score(har):
    parent = ROOT / "research/evidence/scope-window.json"
    demand(
        digest(parent) == PARENT and digest(ROOT / "research/OLD_DIRECTION_PROTOCOL.md") == PLAN,
        "protocol",
    )
    known = json.loads(parent.read_bytes())
    demand(known["har"] == digest(har), "input")
    group = population(har)
    output = {}
    for side, name in enumerate(GROUPS):
        n = len(set(group[side][2]))
        rows = []
        for start in SEEDS:
            for i in range(20):
                both, cuts = draw(group, start + i)
                x, y, people, order = both[side]
                a, _ = variants(*both[1 - side][:2], x)
                ready = int(
                    sum(int(y[j + 24] == q) for j, q in enumerate(a[:36])) >= 24
                    and 3 <= sum(a[:36]) <= 33
                )
                for k, t in enumerate(cuts):
                    prior = known["panels"][name + ("/back" if k % 2 else "/out")]["rows"][len(rows) // 2]
                    demand(prior[:2] == [t, ready], "same window")
                    counts = measure(people, y, a, order, t, k)
                    seen = sum(int(min(u, v) > 0) for u, v, _, _ in counts)
                    tests = [audit(counts, m) for m in (n // 2, n - 1)]
                    for test, old in zip(tests, prior[4:], strict=True):
                        demand(test[2] <= old[0], "oracle relaxation")
                    rows.append([t, ready, seen, *tests])
        stats = [check_cells(rows, j) for j in (0, 1)]
        output[name] = dict(rows=rows, summary=stats, ceiling=[ceiling(n, m) for m in (n // 2, n - 1)])
        print(name, stats[0]["pooled"][5], stats[0]["split"][4][4], flush=True)
    return dict(
        schema="tfcd.old-direction.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        budgets=list(BOUNDS),
        columns=["separate", "both", "all", "partial", "neither", "usable", "additional"],
        panels=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
