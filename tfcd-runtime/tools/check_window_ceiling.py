"""Certify suffix votes with dyadic coordinates and outward-rounded reciprocal distances."""

import json
import struct
from bisect import bisect_right, insort
from math import isqrt
from pathlib import Path

from check_validity import require
from learned_correction_eval import plan
from window_ceiling import score

from tfcd.artifacts import DATA, SOURCES, digest

BOOK = Path(__file__).resolve().parents[1] / "research"
RULE = "323f9d3ccf3421ffab129de8e7bf9b4a6a328a985853d55c3fa3a701e8ef5ebf"
TABLE = "43a45d58154e540c1db6c540fc0e1e73362030f5801b8e8a76c3c1ea6f229f8c"


def vectors(raw, i):
    start = i * 3400 * 8
    ratios = [z.as_integer_ratio() for z in struct.unpack_from("<2720d", raw, start)]
    common = max(den for _, den in ratios)
    coords = [n * (common // d) for n, d in ratios]
    x = list(zip(*[coords[j::4] for j in range(4)], strict=True))
    return x, struct.unpack_from("<680Q", raw, start + 2720 * 8)


def exact(top):
    if top[0][0] == 0:
        return int(sum(2 * y - 1 for d, _, y in top if d == 0) > 0)
    # q <= 2^192 / sqrt(d) < q+1 follows from integer square root.
    low = high = 0
    for d, _, y in top:
        q = isqrt((1 << 384) // d)
        require(q * q * d <= 1 << 384 < (q + 1) * (q + 1) * d, "rounding enclosure")
        low += q if y else -q - 1
        high += q + 1 if y else -q
    require(low > 0 or high < 0, "unresolved margin")
    return int(low > 0)


def lookup(x, y, t, dates):
    ranking = []
    hit = set()
    for i, j in enumerate(reversed(dates), start=1):
        d = sum((a - b) ** 2 for a, b in zip(x[t], x[j], strict=True))
        insort(ranking, (d, -j, y[j]))
        if exact(ranking[:5]) == y[t]:
            hit.add(i)
    return hit


def expand(n):
    k = min(24, n + 1)
    yield k
    while k >= 10:
        k //= 2
        yield k


def backwards(right, now, starts, due):
    # Value at the left edge of each possible interval by backwards induction.
    future = {}
    for t in range(right - 1, right - 21, -1):
        values = {}
        for n in starts[t]:
            value = int(n in now[t])
            if future:
                handoff = list(expand(n)) if t in due else [n]
                value += max(future[key] for key in handoff)
            values[n] = value
        future = values
    return max(future.values())


def independent(doc, raw):
    require(len(doc["rows"]) == 80 and len(raw) == 20 * 3400 * 8, "records")
    charged = 0
    exceptions = {"free": [], "path": []}
    for i in range(20):
        x, y = vectors(raw, i)
        paid = [j for j, b in enumerate(plan(20200 + i, i % 4)) if b]
        require(len(paid) == 248, "dates")
        due = {j + 4 for j in paid}
        possible = {0}
        possible_by_time = {}
        for t in range(680):
            possible_by_time[t] = possible
            if t in due:
                possible = {m for n in possible for m in expand(n)}
        for h, cut in enumerate((160, 300, 420, 560)):
            row = doc["rows"][i * 4 + h]
            require((row["i"], row["cut"]) == (i, cut), "cell")
            admissible = {}
            forced = []
            for t in range(cut, cut + 42):
                end = bisect_right(paid, t - 5)
                require(end >= 24, "full queue")
                allowed = lookup(x, y, t, paid[end - 24 : end])
                require(row["eligible"][t - cut] == sum(2 ** (n - 1) for n in allowed), f"vote {i} {t}")
                if not allowed:
                    forced.append(t - cut)
                admissible[t] = allowed
                charged += 24
            require(forced == row["forced"], "misses")
            free = [20 - sum(a <= e < a + 20 for e in forced) for a in range(23)]
            limited = [
                backwards(end, admissible, possible_by_time, due) for end in range(cut + 20, cut + 43)
            ]
            require(free == row["free"] and limited == row["path"], "dynamic coverage")
            for key, result in (("free", free), ("path", limited)):
                if max(result) < 19:
                    exceptions[key].append([i, cut, max(result)])
    require(exceptions == doc["failures"] and charged == 80640, "failed segments")
    return charged


def verify():
    file = BOOK / "evidence/window-ceiling.json"
    require(digest(file) == TABLE and digest(BOOK / "WINDOW_CEILING_PROTOCOL.md") == RULE, "registration")
    require(digest(DATA / "inputs.bin") == SOURCES["inputs.bin"], "inputs")
    doc = json.loads(file.read_bytes())
    require(score() == doc, "changed upper bound")
    return independent(doc, (DATA / "inputs.bin").read_bytes()), doc["failures"]


if __name__ == "__main__":
    n, failed = verify()
    print("Verified", n, "suffix votes, 1840 windows and both recovery ceilings", failed)
