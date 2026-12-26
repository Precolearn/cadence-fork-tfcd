"""Rebuild coverage in binary64 ranks and independently rescore every delayed ledger."""

import argparse
import gzip
import hashlib
import json
import struct
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_double_receipt import durations
from check_issued_outcome import check_ledger, table
from check_switch_immediate import ENTRY, LIMIT, ORDER, ORIGINAL
from check_switch_sealed import RECORD

from tfcd.artifacts import digest, fixture


def rank(x):
    check(0.2 <= x <= LIMIT, "rank")
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def number(r):
    return struct.unpack(">d", struct.pack(">Q", r))[0]


def holes(bad):
    events = Counter({rank(0.2): 0, rank(LIMIT): 0})
    for lo, hi in bad:
        check(lo < hi, "empty")
        events[rank(lo)] += 1
        events[rank(hi)] -= 1
    blocks = []
    n = 0
    for a, b in pairwise(sorted(events)):
        n += events[a]
        if n == 0:
            blocks.append([number(a), number(b - 1)])
    return blocks


def point(ranges):
    if not ranges:
        return None
    a, b = max(ranges, key=lambda z: Fraction(z[1]) - Fraction(z[0]))
    x = float((Fraction(a) + Fraction(b)) / 2)
    check(a <= x <= b, "midpoint")
    return x


def tape_blocks(folder, kind, size):
    record = json.loads((folder / "segments.json").read_bytes())[kind]
    path = folder / (kind + ".gz")
    trace = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for n in record["records"]:
            chunk = f.read(n * size)
            check(len(chunk) == n * size and n > 0, "block")
            trace.update(chunk)
            yield chunk
        check(not f.read(1), "junk")
    check(
        record == dict(records=record["records"], trace=trace.hexdigest(), archive=digest(path)),
        "checksum",
    )


def order_scores(folder, har, controls, order):
    data = read(har)[0]
    output = {}
    for seed, block in zip(order, tape_blocks(folder, "now", ENTRY.size), strict=True):
        draws = list(samples(data, seed))
        prior = controls[str(seed)]
        records = iter(ENTRY.iter_unpack(block))
        paths = [[], []]
        for i, (_, truth, sig) in enumerate(draws):
            check(sig == prior["inputs"][i], "order")
            for w in range(2):
                labels = truth.copy()
                if w:
                    labels ^= np.isin(np.arange(680), np.r_[160:300, 420:560])
                target = sum(int(y) << j for j, y in enumerate(labels))
                row = {}
                at = 0.2
                while at <= 1.0:
                    lo, end, packed = next(records)
                    check(at == lo and lo < end <= LIMIT, "row coverage")
                    misses = ((int.from_bytes(packed, "little") ^ target) >> 60).bit_count()
                    row[lo] = 620 - misses
                    at = end
                paths[w].append(row)
        check(next(records, None) is None, "unused intervals")
        worlds = {}
        for w, name in enumerate(["fixed", "reversing"]):
            boundaries = sorted({LIMIT}.union(*(row.keys() for row in paths[w])))
            totals = np.zeros(len(boundaries) - 1, int)
            for row in paths[w]:
                idx = np.searchsorted(list(row), boundaries[:-1], side="right") - 1
                totals += np.array(list(row.values()))[idx]
            refs = np.asarray(prior[name]["paired"]).sum(0)
            worlds[name] = [
                [a, b, int(s - refs[0]), int(s - refs[1])]
                for (a, b), s in zip(pairwise(boundaries), totals, strict=True)
            ]
        output[str(seed)] = worlds
    return output


def read_late(block, p, i, y, held):
    codes, lows, ends, raw = zip(*RECORD.iter_unpack(block), strict=True)
    states = table(b"".join(raw))
    correct = states[:, 0] == y
    keep = (states[:, 2] == held).sum(1)
    when, again, _ = durations(correct)
    late = ((when == 0) | (when > 42)).any(1)
    slips = (again != 0).sum(1)
    clean = []
    failed = []
    normal = [j for j, k in enumerate(codes) if not k]
    extra = 0
    totals = []
    check(normal[0] == 0 and lows[0] == 0.2 and ends[normal[-1]] == LIMIT, "full range")
    for c, end in pairwise([*normal, len(codes)]):
        if end != len(codes):
            check(ends[c] == lows[end], "normal partition")
        check(lows[c] < ends[c], "positive interval")
        q = np.flatnonzero(states[c, 1])
        firsts = {}
        for j in range(c + 1, end):
            firsts.setdefault(codes[j] - 1, []).append(j)
        check(
            list(firsts) == q.tolist() and list(codes[c:end]) == sorted(codes[c:end]), "fault addresses"
        )
        for seq in firsts.values():
            check(
                lows[seq[0]] == lows[c]
                and ends[seq[-1]] == ends[c]
                and all(ends[t] == lows[t + 1] for t in seq[:-1]),
                "fault partition",
            )
        extra += end - c - 1 - len(q)
        for n in range(max(map(len, firsts.values()))):
            subset = [c, *[v[n % len(v)] for v in firsts.values()]]
            check_ledger(states[subset], y, p, i, "matched")
        if totals and totals[-1][2] == len(q):
            totals[-1][1] = ends[c]
        else:
            totals.append([lows[c], ends[c], len(q)])
        clean.append(
            [
                lows[c],
                ends[c],
                1,
                int(correct[c].sum()),
                len(q),
                int(states[c, 3].sum()),
                int(keep[c]),
                int(late[c]),
                int(slips[c]),
                0,
                *when[c].tolist(),
                *again[c].tolist(),
            ]
        )
        for j in range(c, end):
            check(lows[j] < ends[j], "rank order")
            if keep[j] < keep[c] or late[j] or slips[j]:
                failed.append(
                    [
                        lows[j],
                        ends[j],
                        codes[j] - 1,
                        *when[j].tolist(),
                        *again[j].tolist(),
                        int(keep[j] - keep[c]),
                    ]
                )
    return dict(segments=len(codes), extra=extra, clean=clean, fail=failed, sites=totals)


def lookup(rows, value):
    j = bisect_right([r[0] for r in rows], value) - 1
    check(0 <= j < len(rows) and rows[j][0] <= value < rows[j][1], "region")
    return rows[j]


def verify(har, folder, report):
    model = json.loads(ORIGINAL.read_bytes())
    tape = json.loads((folder / "segments.json").read_bytes())
    check(
        tape
        == dict(
            schema="tfcd.switch-range-history.v1",
            protocol=digest(ROOT / "research/SWITCH_RANGE_PROTOCOL.md"),
            har=digest(har),
            original=model["immediate"],
            now=tape["now"],
            late=tape["late"],
            immediate=digest(ROOT / "tools/margin_witness.c"),
            driver=digest(ROOT / "tools/switch_range.c"),
        )
        and tape["har"] == model["har"],
        "lineage",
    )
    data = order_scores(folder, har, model["now"]["cells"], ORDER)
    _, x, y = fixture()
    panels = []
    for idx, raw in zip(range(80), tape_blocks(folder, "late", RECORD.size), strict=True):
        p, i = divmod(idx, 20)
        h = x[(i + 10) % 20]
        panels.append(read_late(raw, p, i, y[i], h[:, 1] > h[:, 0]))
    faults = [v[:2] for r in panels for v in r["fail"]]
    sub = [v[:2] for r in panels for v in r["clean"] if v[6] != 680]
    ranges = dict(shift=holes(faults), perfect=holes(sub))
    for j, k in enumerate(["48", "96"]):
        fails = [
            v[:2] for entry in data.values() for runs in entry.values() for v in runs if v[j + 2] < 0
        ]
        ranges["K" + k] = holes(fails)
        ranges["joint" + k] = holes(faults + fails)
    chosen = point(ranges["joint48"])
    ranges["chosen"] = chosen
    counts = {}
    for seed, row in data.items():
        counts[seed] = {}
        for world, runs in row.items():
            a = np.asarray([t[2:] for t in runs])
            score = [] if chosen is None else lookup(runs, chosen)[2:]
            counts[seed][world] = [len(runs), *a.min(0).tolist(), *a.max(0).tolist(), *score]
    selected = None
    if chosen is not None:
        totals = [lookup(q["clean"], chosen)[2:10] for q in panels]
        selected = dict(
            clean=list(map(sum, zip(*totals, strict=True))),
            fault=sum(lookup(q["sites"], chosen)[2] for q in panels),
        )
    check(
        report
        == dict(
            schema="tfcd.switch-range.v1",
            protocol=tape["protocol"],
            parent=digest(ORIGINAL),
            tape=tape,
            allowed=ranges,
            now=counts,
            late=panels,
            selected=selected,
        ),
        "region certificate",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, json.loads(args.report.read_bytes()))
    print("Verified binary64 coverage, paired scores, first passages and delayed failure witnesses.")
