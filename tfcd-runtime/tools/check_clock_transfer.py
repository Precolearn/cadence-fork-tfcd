"""Independent finite-state verifier using raw scalars and sets of pending dates."""

import argparse
import json
import math
import struct
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from check_validity import require

from tfcd.artifacts import DATA, SOURCES, digest

CUTS = (160, 300, 420, 560)


def directions(i):
    source = DATA / "inputs.bin"
    require(digest(source) == SOURCES["inputs.bin"], "fixture")
    with source.open("rb") as f:
        f.seek(3400 * 8 * i)
        points = list(struct.iter_unpack("<4d", f.read(2720 * 8)))
        labels = struct.unpack("<680Q", f.read(680 * 8))
    vectors = []
    for j, (a, b, c, d) in enumerate(points):
        factor = 1 / math.sqrt(a * a + b * b + c * c + d * d)
        vectors.append((a * factor, b * factor, c * factor, d * factor))
        switched = 160 <= j < 300 or 420 <= j < 560
        require(labels[j] == int((b > a) != switched), "binary target")
    return vectors, labels


def blocks(i, cut):
    vectors, labels = directions(i)
    rows = []
    for t in range(cut, cut + 62):
        a, b, c, d = vectors[t]
        row = {}
        for j in range(cut - 62, t - 4):
            u, v, w, z = vectors[j]
            dot = a * u + b * v + c * w + d * z
            if (b > a) != (v > u):
                require(dot < 0.7, "unrelated vote")
            else:
                require((labels[t] == labels[j]) == (j >= cut), "orientation")
            base = math.floor(max(0.0, (dot - 0.7) / 0.3) * 1_000_000)
            row[j - cut] = base + 2 if j >= cut else -max(0, base - 1)
        rows.append(row)
    return rows


def initial(phase):
    old = set(range(phase - 4, -63, -4))
    for n in range(7):
        for past in combinations(range(-6, 0), n):
            known = old.union(past)
            pending = frozenset(
                j + d for j in past for d in (5, 6) if j + d >= 0 and (j + d) % 4 != phase
            )
            yield tuple(sorted(known)), len(known) - len(old), pending


def reachable(weights, phase, budget, *, window=20, start=22, stop=62):
    """Allow running out of questions on any extra date, then reserve only the base.

    At a fixed date, two paths with the same queue and paid history can be
    merged by keeping the earlier last error. It weakly enlarges eligibility.
    """
    required = tuple(range(phase, stop, 4))
    for old, spent, seed in initial(phase):
        if spent > budget:
            continue
        for hidden in range(budget - spent + 1):
            left = budget - spent - hidden

            @lru_cache(maxsize=4096)
            def miss(t, extra, static=old, absent=hidden):
                recent = sorted(j for j in required + extra if j <= t - 5)
                if any(j in recent for j in (t - 6, t - 7)):
                    return False
                if any(j < 0 and (absent or j in static) for j in (t - 6, t - 7)):
                    return False
                retain = max(0, 24 - absent - len(recent))
                older = [j for j in static if j <= t - 5]
                picked = older[len(older) - min(len(older), retain) :] + recent[-24:]
                scores = [weights[t][j] for j in picked]
                scores.sort(key=lambda v: (abs(v), v), reverse=True)
                return sum(scores[:3]) < 0

            paths = {((), seed): -window}
            for t in range(stop):
                successors = {}
                for (paid, due), last in paths.items():
                    active = len(paid) < left
                    # If the cap is spent, future paid dates are now determined.
                    if not active or t in due:
                        previous = last
                        for j in range(max(start, t), stop):
                            if miss(j, paid):
                                if j - previous < window:
                                    break
                                previous = j
                        else:
                            return True
                        if not active:
                            continue
                    ask = t in required or t in due
                    future = due.difference((t,))
                    extra = (*paid, t) if t in due else paid
                    forced = (t >= start or ask) and miss(t, paid)
                    if not forced:
                        key = (extra, future)
                        successors[key] = min(successors.get(key, stop), last)
                    if (forced or ask) and (t < start or t - last >= window):
                        changed = future
                        if ask:
                            changed = future.union(
                                j for j in (t + 5, t + 6) if j not in required and j < stop - 5
                            )
                        key = (extra, changed)
                        prev = t if t >= start else last
                        successors[key] = min(successors.get(key, stop), prev)
                paths = successors
                if not paths:
                    break
            if paths:
                return True
    return False


def verify(panel, indices):
    for i in indices:
        for n, s in enumerate(CUTS):
            rows = blocks(i, s)
            for p, k in enumerate(panel[i][n]):
                require(0 <= k <= 13, "range")
                if k:
                    require(not reachable(rows, p, k - 1), f"lower {i} {s} {p}")
                if k < 13:
                    require(reachable(rows, p, k), f"boundary {i} {s} {p}")
            print(i, s, panel[i][n], round(time.process_time(), 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("indices", type=int, nargs="*")
    args = cli.parse_args()
    verify(json.loads(args.evidence.read_bytes())["intervals"], args.indices or list(range(20)))
