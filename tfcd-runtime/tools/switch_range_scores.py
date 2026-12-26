"""Intersect exact piecewise scores. Each missing receipt is nested in its own clean interval."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from issued_outcome_scores import split_bits
from live_context_eval import ROOT, train_data
from single_fault_scores import SWITCHES, recoveries
from switch_range_eval import (
    DEFERRED,
    DESIGN,
    DRIVER,
    HEADER,
    LOW,
    NOW,
    PARENT,
    PLAN,
    SEEDS,
    STOP,
    SWEEP,
    WIDTH,
)

from tfcd.artifacts import digest, fixture

ROLES = ROOT / "research/evidence/conflict-roles.json"
LINK = "4dfc0a7c8525894075ee8c9973a8dce46edf97d27e38f1e7a47f09255cdd73d5"
WORLDS = ("fixed", "reversing")


def closed_gaps(excluded):
    # Exclusions are half-open. Even one available double is material.
    result = []
    at = LOW
    for a, b in sorted(excluded):
        demand(LOW <= a < b <= STOP, "invalid segment")
        if a > at:
            result.append([at, math.nextafter(a, -math.inf)])
        at = max(at, b)
    if at != STOP:
        result.append([at, 1.0])
    return result


def select(allowed):
    if not allowed:
        return None
    widths = [(Fraction(b) - Fraction(a), -a, a, b) for a, b in allowed]
    _, _, a, b = max(widths)
    return max(a, min(b, float((Fraction(a) + Fraction(b)) / 2)))


def blocks(folder, kind, width, tape):
    item = tape[kind]
    source = folder / (kind + ".gz")
    demand(digest(source) == item["archive"], "file hash")
    mark = hashlib.sha256()
    with gzip.open(source, "rb") as z:
        for n in item["records"]:
            demand(type(n) is int and 1 <= n <= 1000000, "size")
            data = z.read(n * width)
            demand(len(data) == n * width, "short read")
            mark.update(data)
            yield data
        demand(not z.read(1) and mark.hexdigest() == item["trace"], "raw hash")


def exact_totals(deltas, control):
    total = 0
    rows = []
    for a, b in pairwise(sorted(deltas)):
        total += deltas[a]
        rows.append([a, b, total - control[0], total - control[1]])
    demand(
        rows and rows[0][0] == LOW and rows[-1][1] == STOP and total + deltas[STOP] == 0,
        "paired step function",
    )
    return rows


def paired(start, inputs, prior, data, anchors=((LOW, 5), (1.0, 6))):
    x0, y0 = inputs
    ptr = 0
    changes = {w: Counter() for w in WORLDS}
    for i in range(20):
        _, truth, ids = hard.draw_balanced(x0, y0, np.random.default_rng([start + i, 55]))
        demand(
            hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest() == prior["inputs"][i],
            "sample",
        )
        for world in WORLDS:
            y = truth.copy()
            if world == "reversing":
                y[160:300] ^= 1
                y[420:560] ^= 1
            anchor = prior[world]["paired"][i]
            left = LOW
            while left < STOP:
                lo, hi, bits = NOW.unpack_from(data, ptr)
                ptr += NOW.size
                demand(lo == left and lo < hi <= STOP, "immediate partition")
                hits = int(
                    (np.unpackbits(np.frombuffer(bits, "u1"), bitorder="little")[60:] == y[60:]).sum()
                )
                for point, j in anchors:
                    if lo <= point < hi:
                        demand(hits == anchor[j], "anchor score")
                changes[world][lo] += hits
                changes[world][hi] -= hits
                left = hi
    demand(ptr == len(data), "trailing orders")
    return {w: exact_totals(changes[w], [prior[w]["base"][k] for k in ("K48", "K96")]) for w in WORLDS}


def clean_partitions(headers, asked):
    demand(len(headers) == len(asked), "query rows")
    k = 0
    left = LOW
    while left < STOP:
        demand(k < len(headers), "missing normal segment")
        code, a, b = headers[k]
        demand(code == 0 and a == left and a < b <= STOP, "normal coverage")
        group = [[k]]
        k += 1
        for t in np.flatnonzero(asked[group[0][0]]):
            fault = []
            edge = a
            while edge < b:
                demand(k < len(headers), "missing fault segment")
                current, start, edge2 = headers[k]
                demand(current == t + 1 and start == edge and edge < edge2 <= b, "nested fault coverage")
                fault.append(k)
                k += 1
                edge = edge2
            group.append(fault)
        yield group
        left = b
    demand(k == len(headers), "unknown path")


def assess(states, truth, hold):
    right = states[:, 0] == truth
    held = (states[:, 2] == hold).sum(1)
    first = recoveries(right)
    weak = []
    for j, start in enumerate(SWITCHES):
        prefix = np.pad(right[:, start : start + 62].cumsum(1), ((0, 0), (1, 0)))
        miss = prefix[:, 20:] - prefix[:, :-20] < 19
        later = (first[:, j, None] > 0) & (first[:, j, None] < np.arange(20, 63))
        bad = later & miss
        weak.append(np.where(bad.any(1), bad.argmax(1) + 20, 0))
    slip = np.stack(weak, axis=1)
    late = ((first > 42) | (first == 0)).any(1)
    return (
        first,
        slip,
        np.column_stack(
            [
                np.ones(len(right), int),
                right.sum(1),
                states[:, 1].sum(1),
                states[:, 3].sum(1),
                held,
                late,
                (slip > 0).sum(1),
            ]
        ),
    )


def grade_family(data, p, i, truth, hold, prior):
    headers = [HEADER.unpack_from(data, n) for n in range(0, len(data), WIDTH)]
    packed = np.frombuffer(data, "u1").reshape(-1, WIDTH)[:, HEADER.size :].copy()
    states = np.unpackbits(packed, axis=1, bitorder="little").reshape(-1, 7, 680).astype(bool)
    first, slip, summary = assess(states, truth, hold)
    clean = []
    errors = []
    changes = Counter()
    split = 0
    for group in clean_partitions(headers, states[:, 1]):
        c = group[0][0]
        _, a, b = headers[c]
        indices = [k for seq in group for k in seq]
        length = max(map(len, group))
        split += sum(len(row) - 1 for row in group)
        sites = np.array([headers[v[0]][0] - 1 for v in group])
        for j in range(length):
            selected = [v[min(j, len(v) - 1)] for v in group]
            split_bits(states[selected], sites, p, i, truth, "matched")
        lost = summary[:, 4] < summary[c, 4]
        chart = np.column_stack([summary, lost])
        clean.append([a, b, *chart[c].tolist(), *first[c].tolist(), *slip[c].tolist()])
        for k in indices:
            code, lo, hi = headers[k]
            if summary[k, 5] or summary[k, 6] or lost[k]:
                errors.append(
                    [
                        lo,
                        hi,
                        code - 1,
                        *first[k].tolist(),
                        *slip[k].tolist(),
                        int(summary[k, 4] - summary[c, 4]),
                    ]
                )
            if k != c:
                changes[lo] += 1
                changes[hi] -= 1
        for boundary, key, idx in [(LOW, "LHL", 0), (STOP, "LHH", -1)]:
            if boundary in (a, b):
                old = prior[f"{key}/{p}"]["rows"][i]
                section = [r[idx] for r in group[1:]]
                demand(
                    old["clean"][:8] == chart[c].tolist()
                    and old["fault"][:8] == chart[section].sum(0).tolist(),
                    "delayed endpoints",
                )
    active = 0
    counts = []
    for a, b in pairwise(sorted(changes)):
        active += changes[a]
        if counts and counts[-1][2] == active:
            counts[-1][1] = b
        else:
            counts.append([a, b, active])
    return dict(segments=len(headers), extra=split, clean=clean, fail=errors, sites=counts)


def pick(rows, point):
    found = [r for r in rows if r[0] <= point < r[1]]
    demand(len(found) == 1, "membership")
    return found[0]


def regions(now, late):
    losses = {k: [] for k in ["K48", "K96", "shift", "perfect"]}
    for record in now.values():
        for runs in record.values():
            for a, b, m, n in runs:
                if m < 0:
                    losses["K48"].append((a, b))
                if n < 0:
                    losses["K96"].append((a, b))
    for row in late:
        losses["shift"].extend((a, b) for a, b, *_ in row["fail"])
        losses["perfect"].extend((v[0], v[1]) for v in row["clean"] if v[6] < 680)
    valid = {k: closed_gaps(v) for k, v in losses.items()}
    for name in ["K48", "K96"]:
        valid["joint" + name[1:]] = closed_gaps(losses[name] + losses["shift"])
    valid["chosen"] = select(valid["joint48"])
    return valid


def package(now, late, point):
    table = {}
    for name, worlds in now.items():
        table[name] = {}
        for w, rows in worlds.items():
            worst = [min(q[j] for q in rows) for j in (2, 3)]
            best = [max(q[j] for q in rows) for j in (2, 3)]
            selected = pick(rows, point)[2:] if point is not None else []
            table[name][w] = [len(rows), *worst, *best, *selected]
    if point is None:
        return table, None
    normal = [pick(v["clean"], point)[2:10] for v in late]
    fault = sum(pick(v["sites"], point)[2] for v in late)
    return table, dict(clean=np.sum(normal, axis=0).tolist(), fault=fault)


def score(folder, har, parent=ROLES):
    demand(digest(parent) == LINK and digest(DESIGN) == PLAN and digest(SWEEP) == DEFERRED, "lineage")
    prior = json.loads(parent.read_bytes())
    tape = json.loads((folder / "segments.json").read_bytes())
    demand(
        tape
        == dict(
            schema="tfcd.switch-range-history.v1",
            protocol=PLAN,
            har=digest(har),
            original=PARENT,
            now=tape["now"],
            late=tape["late"],
            immediate=DRIVER,
            driver=DEFERRED,
        )
        and prior["har"] == tape["har"]
        and prior["immediate"] == PARENT,
        "source",
    )
    data = train_data(har)[0][:2]
    now = {}
    for seed, raw in zip(SEEDS, blocks(folder, "now", NOW.size, tape), strict=True):
        now[str(seed)] = paired(seed, data, prior["now"]["cells"][str(seed)], raw)
    _, x, y = fixture()
    late = []
    for idx, raw in zip(range(80), blocks(folder, "late", WIDTH, tape), strict=True):
        p, i = divmod(idx, 20)
        target = x[(i + 10) % 20, :, :2].argmax(1)
        late.append(grade_family(raw, p, i, y[i], target, prior["delayed"]))
    valid = regions(now, late)
    table, total = package(now, late, valid["chosen"])
    print(valid, total, flush=True)
    return dict(
        schema="tfcd.switch-range.v1",
        protocol=PLAN,
        parent=LINK,
        tape=tape,
        allowed=valid,
        now=table,
        late=late,
        selected=total,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
