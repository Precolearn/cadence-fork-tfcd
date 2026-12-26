"""Verify held-order vetoes by a signed sweep with an independently sorted edge union."""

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
from check_cut_elimination import WORLDS, allocate, sweep
from check_followup_immediate import HELD, PRIOR, points

from tfcd.artifacts import digest


def continuous(items):
    kept = []
    for a, b in items:
        if kept and kept[-1][1] == a:
            kept[-1][1] = b
        else:
            kept.append([a, b])
    return kept


def consolidate(span, by_seed):
    label, a, b = span
    starts = sorted({lo for _, columns in by_seed for lo, _, _ in columns})
    check(starts[0] == a and starts[-1] < b, "range")
    ends = [*starts[1:], b]
    table = []
    sign = hashlib.sha256()
    for x in starts:
        sign.update(struct.pack("<d", x))
    for seed, cols in by_seed:
        rows = []
        for left, right in zip(starts, ends, strict=True):
            match = [pair for low, high, pair in cols if low <= left and right <= high]
            check(len(match) == 1, "partition")
            rows.append(match[0])
        for world, gaps in zip(WORLDS, zip(*rows, strict=True), strict=True):
            table.append((seed, world, gaps))
            for q in gaps:
                sign.update(struct.pack("<i", q))
    records = []
    focus = []
    for j, (left, right) in enumerate(zip(starts, ends, strict=True)):
        seed, world, gaps = min(table, key=lambda entry: entry[2][j])
        n = sum(v[j] < 0 for _, _, v in table)
        records.append([left, right, gaps[j], seed, world, n])
        if any(v[j] < 0 for s, _, v in table if s == 2027085501):
            focus.append((left, right))
    high = max(row[2] for row in records)
    return dict(
        name=label,
        span=[a, b],
        records=records,
        survive=continuous([r[:2] for r in records if r[-1] == 0]),
        focus_reject=continuous(focus),
        peak=high,
        best=continuous([r[:2] for r in records if r[2] == high]),
        signature=sign.hexdigest(),
    )


def verify(folder, immediate, har, report):
    protocol = digest(ROOT / "research/CUT_HELD_PROTOCOL.md")
    info = json.loads((folder / "groups.json").read_bytes())
    draws = json.loads(immediate.read_bytes())
    previous = json.loads(PRIOR.read_bytes())
    sha = digest(har)
    check(draws["points"] == points() and draws["har"] == sha == previous["tape"]["har"], "source")
    path = folder / "cuts.gz"
    spans = [(code, a, b) for code, a, b, _ in points().values()]
    candidates = [(k, code, value) for k, (code, _, _, value) in points().items()]
    data = read(har)[0]
    trail = hashlib.sha256()
    groups = []
    history = []
    columns = [[] for _ in spans]
    sizes_total = 0
    with gzip.open(path, "rb") as f:
        for seed, entry in zip(HELD, info["groups"], strict=True):
            ref = draws["cells"][str(seed)]
            tokens = []
            changes = [defaultdict(lambda: [0, 0, 0, 0]) for _ in spans]
            controls = [0, 0]
            sizes = entry["sizes"]
            check(len(sizes) == 40, "pairs")
            for i, (x, y, order) in enumerate(samples(data, seed)):
                tokens.append(order)
                for j, world in enumerate(WORLDS):
                    n = sizes[2 * i + j]
                    check(len(spans) <= n < 100000, "size")
                    chunk = f.read(n * 112)
                    check(len(chunk) == n * 112, "length")
                    trail.update(chunk)
                    sizes_total += n
                    if j:
                        y[160:300] ^= 1
                        y[420:560] ^= 1
                    control = int((nearest(x, y, 48) == y[60:]).sum())
                    controls[j] += control
                    mask = sum(int(z) << t for t, z in enumerate(y))
                    current = ref[world]["paired"][i]
                    check(control == current[0], "control")
                    found = allocate(chunk, spans, mask, j, changes, candidates)
                    for k, val in found.items():
                        check(val == current[draws["order"].index(k)], "midpoint")
            check(tokens == ref["inputs"], "draw")
            for span, table, saved in zip(spans, changes, columns, strict=True):
                _, rows = sweep(span, table, controls)
                saved.append((seed, rows))
            groups.append(dict(seed=seed, orders=tokens, sizes=sizes))
            history.append(
                dict(
                    seed=seed,
                    controls=controls,
                    regions=[dict(name=k, span=[x, y0]) for k, x, y0 in spans],
                )
            )
        check(not f.read(1), "extra")
    parent = digest(PRIOR)
    check(
        info
        == dict(
            schema="tfcd.cut-held-inputs.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/cut_elimination.c"),
            har=sha,
            groups=groups,
            archive=digest(path),
            trace=trail.hexdigest(),
        ),
        "inputs",
    )
    panels = [consolidate(s, c) for s, c in zip(spans, columns, strict=True)]
    expected = dict(
        schema="tfcd.cut-held.v1",
        protocol=protocol,
        parent=parent,
        tape=info,
        history=history,
        paths=sizes_total,
        panels=panels,
    )
    check(json.loads(report.read_bytes()) == expected, "all worlds and ties")
    print(
        "Verified",
        sizes_total,
        "paths,",
        sum(len(p["records"]) for p in panels),
        "bands, 12,800 person-level scores.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["folder", "immediate", "har", "report"]:
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    verify(**vars(opt))
