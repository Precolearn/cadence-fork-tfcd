"""Check quotas with scalar streams, packed ballot counts and an ordered urn."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from math import comb, perm
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, check
from check_disagreement_route import SPANS
from check_intent_timing import intention

from tfcd.artifacts import digest

KEYS = ["block", "last", "global", "first", "end", "front", "back", "next_block", "next_global"]
REFS = ["block", "chronological", "shuffled"]
MASS = [4**8, comb(32, 8), perm(32, 8)]
PARENT = ROOT / "research/evidence/zero-point.json"
ORIGINAL = PARENT.with_name("disagreement-route.json")
PLAN = ROOT / "research/INTENT_QUOTA_PROTOCOL.md"


def ballot(path, segmented):
    # Each 32-bit lane stores the count with one more unit of remaining credit.
    # Even counting every subset of any fixed size gives at most C(32,16).
    n = len(path)
    check(0 < n <= 32 and n % 4 == 0, "width")
    k = n // 4
    ways = [1] + [0] * k
    if segmented:
        for i in range(k):
            v = ways[i]
            ways[i + 1] = sum(v << (32 * x) if x >= 0 else v >> 32 for x in path[4 * i : 4 * i + 4])
        count = 4**k
    else:
        for d in path:
            for j in range(k, 0, -1):
                v = ways[j - 1]
                ways[j] += v << (32 * d) if d >= 0 else v >> 32
        count = comb(n, k)
    alive = paid = 0
    x = ways[k]
    for j in range(k + 1):
        mass = x & 0xFFFFFFFF
        alive += mass
        paid += mass * j
        x >>= 32
    check(not x and alive <= count, "counts")
    return [alive, paid - (count - alive), sum(path) * count // 4]


@lru_cache(maxsize=50000)
def urn(plus, minus, zero, k, credit=0):
    n = plus + minus + zero
    if credit < 0:
        return 0, -perm(n, k)
    if not k:
        return 1, credit
    good = score = 0
    for count, next_p, next_m, next_z, inc in (
        (plus, plus - 1, minus, zero, 1),
        (minus, plus, minus - 1, zero, -1),
        (zero, plus, minus, zero - 1, 0),
    ):
        if count:
            ok, value = urn(next_p, next_m, next_z, k - 1, credit + inc)
            good += count * ok
            score += count * value
    return good, score


def random_orders(path):
    k = len(path) // 4
    alive, credit = urn(path.count(1), path.count(-1), path.count(0), k)
    return [alive, credit, sum(path) * perm(len(path), k) // 4]


def picks(wish, distributed):
    out = bytearray(32)
    if distributed:
        for j in range(0, 32, 4):
            location = wish.find(b"\x01", j, j + 3)
            if location < 0:
                out[j + 3] = 2
            else:
                out[location] = 1
    else:
        count = 0
        for j, will in enumerate(wish):
            if j - count == 24:
                out[j] = 2
            elif will and count < 8:
                out[j] = 1
            count += bool(out[j])
    return out


def charge(path, marks):
    before = credit = 0
    record = [0] * 13
    for v, tag in zip(path, marks, strict=True):
        if not tag:
            continue
        record[2 + tag] += 1
        record[4 + tag] += int(not v)
        record[8 + tag] += v
        before += v
        if credit >= 0:
            record[6 + tag] += int(bool(v))
            record[10 + tag] += v
            credit += v
    record[:3] = [before, credit, int(credit < 0)]
    check(record[3] + record[4] == 8 and credit >= -1, "issued")
    return record


def account(scores, control, keep):
    totals = {name: matrix[keep].sum(0).tolist() for name, matrix in zip(KEYS, scores, strict=True)}
    base = {name: matrix[keep].sum(0).tolist() for name, matrix in zip(REFS, control, strict=True)}
    passed = bool(keep.any())
    for j in (0, 1):
        current = totals["block"][j]
        if (
            current <= max(totals[k][j] for k in ("next_block", "first", "end"))
            or current * 65536 <= base["block"][2 - j]
        ):
            passed = False
    return dict(paths=int(keep.sum()), policy=totals, null=base, pass_timing=passed)


def check_panel(rows, trace):
    paths = []
    for a, k, _, _, y in rows.tolist():
        changes = []
        for i in range(60, 680):
            if a[i] != k[i]:
                changes.append(1 if y[i] != k[i] else -1)
                if len(changes) == 32:
                    break
        changes.extend([0] * (32 - len(changes)))
        paths.append(changes)
    trace.update(np.array(paths, dtype="i1").tobytes())
    two = [intention(row, 2) for row in paths]
    last = [intention(row, 1) for row in paths]
    other = two[20:] + two[:20]
    fixed = [
        bytes(int(j in indices) for j in range(32))
        for indices in (range(0, 32, 4), range(3, 32, 4), range(8), range(24, 32))
    ]
    stats = []
    for sequence, block in [
        (two, True),
        (last, True),
        (two, False),
        *((None, arm) for arm in fixed),
        (other, True),
        (other, False),
    ]:
        calls = [picks(s, block) for s in sequence] if sequence else [block] * len(paths)
        values = np.array([charge(row, p) for row, p in zip(paths, calls, strict=True)], dtype="<i2")
        trace.update(b"".join(calls))
        trace.update(values.tobytes())
        stats.append(values)
    null = []
    for rule in (lambda x: ballot(x, True), lambda x: ballot(x, False), random_orders):
        entries = np.array([rule(row) for row in paths], dtype="<i8")
        trace.update(entries.tobytes())
        null.append(entries)
    absent = np.array([p.count(0) for p in paths])
    return dict(
        all=account(stats, null, absent >= 0),
        complete=account(stats, null, absent == 0),
        missing=int(absent.sum()),
        fewest=32 - int(absent.max()),
    )


def verify(previous, extra, report):
    stamp = hashlib.sha256()
    panels = {}
    for folder, ref, spans in [(previous, ORIGINAL, SPANS), (extra, PARENT, [("held", 512)])]:
        meta = json.loads(ref.read_bytes())["tape"]
        path = folder / "proposals.gz"
        check(
            digest(path) == meta["archive"] and json.loads((folder / "groups.json").read_bytes()) == meta,
            "orders",
        )
        with gzip.open(path, "rb") as f:
            for title, n in spans:
                body = f.read(n * 17000)
                check(len(body) == n * 17000, "missing")
                data = np.unpackbits(np.frombuffer(body, "u1"), bitorder="little").reshape(-1, 2, 5, 680)
                panels[title] = {
                    name: check_panel(data[:, w], stamp) for w, name in enumerate(["fixed", "reversing"])
                }
                print(title, flush=True)
            check(not f.read(1), "suffix")
    out = dict(
        schema="tfcd.intent-quota.v1",
        protocol=digest(PLAN),
        parent=digest(PARENT),
        original=digest(ORIGINAL),
        trace=stamp.hexdigest(),
        fields=[
            "free",
            "paid",
            "stopped",
            "voluntary",
            "forced",
            "blank_v",
            "blank_f",
            "used_v",
            "used_f",
            "free_v",
            "free_f",
            "paid_v",
            "paid_f",
        ],
        mass=dict(zip(REFS, MASS, strict=True)),
        numerators=["alive", "paid", "free"],
        panels=panels,
    )
    check(out == json.loads(report.read_bytes()), "scheduled choices and exact nulls")
    print("Verified 555,840 allocations and 185,280 exact baselines.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "extra", "report"):
        p.add_argument(key, type=Path)
    verify(**vars(p.parse_args()))
