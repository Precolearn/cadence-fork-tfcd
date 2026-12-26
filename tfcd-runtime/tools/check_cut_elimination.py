"""Reconstruct each surviving cut set by signed starts and ends on paired trajectories."""

import argparse
import gzip
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

from check_bank_count import nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_negative_split import NAMES, change
from check_policy_immediate import PANEL, POLICIES, STARTS, panel

from tfcd.artifacts import digest

FIRST = [2027052501, 2027073001, 2027074501, 2027062301, 2027073601, 2027031001, 2027031201]
SEEDS = list(dict.fromkeys(FIRST + [n for n in STARTS if n != 2027072101]))
LABELS = [str(t) + "/" + NAMES[k] for t in [250, 254] for k in [1, 2, 5]]
ANCHOR = ROOT / "research/evidence/policy-check.json"
WORLDS = ("fixed", "reversing")


def allocate(raw, spans, truth, world, events, selected=()):
    offset = 0
    found = {}
    for slot, (label, a, b) in enumerate(spans):
        num, key = label.split("/")
        code = bytes([int(num), NAMES.index(key)])
        x = a
        while x < b:
            row = raw[offset : offset + 112]
            check(len(row) == 112 and row[:2] == code, "path key")
            lo, hi, n, writes = struct.unpack_from("<ddII", row, 88)
            check(-32 <= lo <= x < hi <= 32 and x in (a, lo), "coverage")
            check(writes <= n and bool(row[87] & 2) == (n > 0), "branch")
            stop = min(hi, b)
            issued = int.from_bytes(row[2:87], "little")
            hits = 620 - ((issued ^ truth) >> 60).bit_count()
            change(events[slot], world, x, stop, hits)
            change(events[slot], 2 + world, x, stop, 1)
            for name, kind, point in selected:
                if label == kind and x <= point < stop:
                    check(name not in found, "overlapping point")
                    found[name] = hits
            x = stop
            offset += 112
    check(offset == len(raw) and len(found) == len(selected), "coverage end")
    return found


def sweep(span, table, base, people=20):
    label, a, b = span
    edges = sorted(table)
    check(edges[0] == a and edges[-1] == b, "bounds")
    levels = [0] * 4
    columns = []
    kept = []
    signs = hashlib.sha256()
    for pos, x in enumerate(edges):
        for k, val in enumerate(table[x]):
            levels[k] += val
        if x == b:
            break
        check(levels[2:] == [people] * 2, "multiplicity")
        pair = [levels[k] - base[k] for k in range(2)]
        signs.update(struct.pack("<d", x))
        columns.append((x, edges[pos + 1], pair))
        if min(pair) >= 0:
            if kept and kept[-1][1] == x:
                kept[-1][1] = edges[pos + 1]
            else:
                kept.append([x, edges[pos + 1]])
    check(not any(levels), "unbalanced")
    for k in range(2):
        for _, _, delta in columns:
            signs.update(struct.pack("<i", delta[k]))
    result = dict(
        name=label,
        span=[a, b],
        segments=len(columns),
        worst=[min(pair[k] for _, _, pair in columns) for k in range(2)],
        best_floor=max(min(pair) for _, _, pair in columns),
        kept=kept,
        signature=signs.hexdigest(),
    )
    return result, columns


def validate_old(batch, book, spans, base):
    seed = batch["seed"]
    check(seed in book["starts"], "missing policy batch")
    idx = book["starts"].index(seed)
    for name in POLICIES:
        if name.startswith("local"):
            continue
        point = book["tape"]["settings"][name]
        target = panel(name)
        found = [
            v for (label, rows) in spans if label == target for low, h, v in rows if low <= point < h
        ]
        if found:
            col = book["order"].index(name)
            check(
                found == [[book["now"][w][idx][col] - base[k] for k, w in enumerate(WORLDS)]],
                "frozen score",
            )


def verify(folder, har, report, policies=ANCHOR, followup=None):
    plan = digest(ROOT / "research/CUT_ELIMINATION_PROTOCOL.md")
    info = json.loads((folder / "groups.json").read_bytes())
    path = folder / "cuts.gz"
    earlier = json.loads(PANEL.read_bytes())
    old = json.loads(policies.read_bytes())
    check(earlier["meta"]["har"] == digest(har) and old["split"] == digest(PANEL), "prior")
    alive = {k: earlier["panels"][k]["passed"] for k in LABELS}
    train = read(har)[0]
    trace = hashlib.sha256()
    records = []
    rejected = {}
    total = 0
    frozen = [] if followup is None else [(k, v[0], v[3]) for k, v in followup["points"].items()]
    with gzip.open(path, "rb") as stream:
        for step, batch in enumerate(info["groups"]):
            seed = batch["seed"]
            check(step < len(SEEDS) and seed == SEEDS[step] and any(alive.values()), "sequence")
            check(len(batch["sizes"]) == 40 and len(batch["orders"]) == 20, "sample count")
            spans = [(name, low, h) for name, runs in alive.items() for low, h in runs]
            tables = [defaultdict(lambda: [0] * 4) for _ in spans]
            base = [0, 0]
            for i, (x, y, stamp) in enumerate(samples(train, seed)):
                check(stamp == batch["orders"][i], "order")
                for j, w in enumerate(WORLDS):
                    if j:
                        y[160:300] ^= 1
                        y[420:560] ^= 1
                    count = batch["sizes"][2 * i + j]
                    check(0 < count < 100000, "size")
                    data = stream.read(count * 112)
                    check(len(data) == count * 112, "short")
                    trace.update(data)
                    total += count
                    base[j] += int((nearest(x, y, 48) == y[60:]).sum())
                    truth = sum(int(v) << k for k, v in enumerate(y))
                    hits = allocate(data, spans, truth, j, tables, frozen)
                    if followup is not None:
                        row = followup["cells"][str(seed)][w]["paired"][i]
                        for key, n in hits.items():
                            check(row[followup["order"].index(key)] == n, "individual followup")
            regions = []
            view = []
            passed = {name: [] for name in LABELS}
            for span, tbl in zip(spans, tables, strict=True):
                region, columns = sweep(span, tbl, base)
                regions.append(region)
                passed[span[0]].extend(region["kept"])
                view.append((span[0], columns))
            validate_old(batch, old, view, base)
            records.append(dict(seed=seed, controls=base, regions=regions))
            for k in LABELS:
                if alive[k] and not passed[k]:
                    rejected[k] = seed
            alive = passed
        check(not stream.read(1), "extra path")
    check(len(records) == len(SEEDS) or not any(alive.values()), "early stop")
    check(
        info
        == dict(
            schema="tfcd.cut-inputs.v1",
            protocol=plan,
            driver=digest(ROOT / "tools/cut_elimination.c"),
            parent=digest(PANEL),
            har=digest(har),
            groups=info["groups"],
            archive=digest(path),
            trace=trace.hexdigest(),
        ),
        "input",
    )
    expected = dict(
        schema="tfcd.cut-elimination.v1",
        protocol=plan,
        parent=digest(PANEL),
        tape=info,
        paths=total,
        history=records,
        eliminated=rejected,
        surviving=alive,
    )
    check(expected == json.loads(report.read_bytes()), "signed sweep")
    print(
        "Verified",
        total,
        "paths,",
        sum(u["segments"] for batch in records for u in batch["regions"]),
        "joint segments and",
        len(records),
        "batches.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--policies", type=Path, default=ANCHOR)
    p.add_argument("--followup", type=Path)
    opt = p.parse_args()
    verify(
        opt.folder,
        opt.har,
        opt.report,
        opt.policies,
        None if opt.followup is None else json.loads(opt.followup.read_bytes()),
    )
