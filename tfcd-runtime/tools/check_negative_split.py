"""Rebuild each threshold sweep by signed starts and stops, including event ties."""

import argparse
import gzip
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_negative_table import delay

from tfcd.artifacts import digest, fixture

NAMES = ["vote_high", "vote_low", "fast_high", "fast_low", "gap_high", "gap_low", "local_against"]
PARENT = ROOT / "research/evidence/negative-table.json"


def batches(folder, info):
    trace = hashlib.sha256()
    check(len(info["counts"]) == 42, "panel count")
    with gzip.open(folder / "branches.gz", "rb") as tape:
        for j, n in enumerate(info["counts"]):
            size = 622 if j < 2 else 112
            check(isinstance(n, int) and n >= 14, "count")
            block = tape.read(size * n)
            check(len(block) == size * n, "short read")
            trace.update(block)
            yield [block[q : q + size] for q in range(0, len(block), size)]
        check(not tape.read(1) and trace.hexdigest() == info["trace"], "trace end")


def partition(records, keys):
    ptr = 0
    for key in keys:
        code = bytes(key)
        left = -32.0
        parts = []
        while ptr < len(records) and records[ptr][:2] == code:
            raw = records[ptr]
            ptr += 1
            a, b, n, fired = struct.unpack("<ddII", raw[-24:])
            sample = raw[2:-24]
            check(a == left and a < b <= 32.0 and math.isfinite(a), "broken chain")
            check(n >= fired and bool(sample[-1] & 2) == bool(n), "inconsistent count")
            parts.append((a, b, n, fired, sample))
            left = b
        check(left == 32.0, "missing end")
        if key[1] == 6:
            check(len(parts) == 1, "extra no-cut branch")
        else:
            for row, flag in zip([parts[0], parts[-1]], [key[1] % 2 == 0, key[1] % 2 == 1], strict=True):
                check(row[3] == row[2] * flag, "terminal action")
        yield key, parts
    check(ptr == len(records), "unknown group")


def change(events, channel, lo, hi, score):
    events[lo][channel] += score
    events[hi][channel] -= score


def combine(events, minimum, controls, constant):
    xs = sorted(events)
    check(xs[0] == -32 and xs[-1] == 32, "domain")
    vals = [0] * 4
    stamp = hashlib.sha256()
    traces = [bytearray() for _ in vals]
    safe, live, joint = [], [], []
    columns = []
    for i, x in enumerate(xs):
        for k, v in enumerate(events[x]):
            vals[k] += v
        if x == 32:
            break
        stamp.update(struct.pack("<d", x))
        u, v, p, q = vals
        p -= controls[0][0]
        q -= controls[1][0]
        for book, s in zip(traces, [u, v, p, q], strict=True):
            book.extend(struct.pack("<i", s))
        ok = v >= u >= minimum
        now = min(p, q) >= 0
        columns.append((x, [p, q], ok))
        for runs, yes in [(safe, ok), (live, now), (joint, ok and now)]:
            if yes:
                if runs and runs[-1][-1] == x:
                    runs[-1][-1] = xs[i + 1]
                else:
                    runs.append([x, xs[i + 1]])
    check(vals == [0] * 4, "unclosed intervals")
    for data in traces:
        stamp.update(data)
    pick = None
    if joint and not constant:
        a, b = min(joint, key=lambda r: (r[0] - r[1], r[0]))
        pick = (a + b) / 2
        if not a <= pick < b:
            pick = a
    choice = columns[0][1] if constant else None
    if pick is not None:
        choice = next(pair for x, pair, _ in reversed(columns) if x <= pick)
    return dict(
        segments=len(columns),
        delayed=safe,
        immediate=live,
        passed=joint,
        worst=[min(pair[k] for _, pair, _ in columns) for k in range(2)],
        best_floor=max((min(pair) for _, pair, ok in columns if ok), default=None),
        midpoint=pick,
        at_choice=choice,
        sweep=stamp.hexdigest(),
    )


def gold_masks(har, batch):
    out = []
    changed = sum(1 << j for j in [*range(160, 300), *range(420, 560)])
    for i, (_, labels, h) in enumerate(samples(read(har)[0], 2027072101)):
        check(h == batch["orders"][i], "seed")
        orig = sum(int(v) << j for j, v in enumerate(labels))
        out.extend([orig, orig ^ changed])
    return out


def verify(folder, har, report):
    info = json.loads((folder / "counts.json").read_bytes())
    prior = json.loads(PARENT.read_bytes())
    batch = prior["tape"]["batches"][0]
    meta = dict(
        schema="tfcd.negative-split-input.v1",
        protocol=digest(ROOT / "research/NEGATIVE_SPLIT_PROTOCOL.md"),
        parent=digest(PARENT),
        driver=digest(ROOT / "tools/negative_split.c"),
        har=digest(har),
        archive=digest(folder / "branches.gz"),
        counts=info["counts"],
        trace=info["trace"],
    )
    check(info == meta and meta["har"] == prior["tape"]["har"] and batch["seed"] == 2027072101, "inputs")
    gold = gold_masks(har, batch)
    base, peer = fixture()[1][[17, 7]]
    groups = {(t, k): defaultdict(lambda: [0] * 4) for t in (254, 250) for k in range(6, -1, -1)}
    refs = {(t, k, b): hashlib.sha256() for t, k in groups if k < 6 for b in (t, t - 2)}
    retained = {key: [[], []] for key in groups}
    for j, records in enumerate(batches(folder, info)):
        for key, parts in partition(records, groups):
            t, k = key
            if k < 6:
                for idx, b in [(0, t - k % 2 * 2), (-1, t - 2 + k % 2 * 2)]:
                    expected = prior["records"][b]
                    blob = parts[idx][-1]
                    if j < 2:
                        item = expected["late"][j]
                        check(
                            hashlib.sha256(blob[:-1]).hexdigest() == item["digest"]
                            and blob[-1] == item["seen"],
                            "delay anchor",
                        )
                    else:
                        check(blob[-1] == expected["addresses"][j % 2][(j - 2) // 2], "seen")
                        refs[t, k, b].update(blob[:-1])
            for a, b, n, fired, sample in parts:
                if j < 2:
                    result = delay(sample, [-1, 8][j], base, peer)
                    row = result["row"]
                    retained[key][j].append([a, b, *row[1:], n, fired, sample[-1], result["digest"]])
                    hits = row[4] if all(1 <= v <= 42 for v in row[5:9]) and not any(row[9:]) else -1
                    change(groups[key], j, a, b, hits)
                else:
                    miss = ((int.from_bytes(sample[:-1], "little") ^ gold[j - 2]) >> 60).bit_count()
                    change(groups[key], 2 + j % 2, a, b, 620 - miss)
    for (_, _, b), hashed in refs.items():
        check(hashed.hexdigest() == prior["records"][b]["digest"], "immediate anchor")
    panels = {}
    for (t, k), diff in groups.items():
        row = combine(diff, prior["records"][254]["late"][0]["row"][4], batch["controls"], k == 6)
        row["retained"] = retained[t, k]
        panels[f"{t}/{NAMES[k]}"] = row
    expected = dict(
        schema="tfcd.negative-split.v1",
        protocol=meta["protocol"],
        parent=meta["parent"],
        meta=info,
        panels=panels,
    )
    check(json.loads(report.read_bytes()) == expected, "signed sweep")
    print(
        "Verified",
        sum(info["counts"]),
        "paths and",
        sum(p["segments"] for p in panels.values()),
        "joint segments.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    verify(opt.folder, opt.har, opt.report)
