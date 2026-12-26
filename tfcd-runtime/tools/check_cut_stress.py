"""Check stress orders by signed events, explicit prefix intersections and paired totals."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from check_bank_count import nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_cut_elimination import WORLDS, allocate, sweep
from check_cut_held import consolidate, continuous
from check_followup_immediate import SEEDS as HISTORY

from tfcd.artifacts import digest

NEW = list(range(2027090101, 2027141301, 100))
PARENT = ROOT / "research/evidence/cut-held.json"


def first_veto(span, by_seed):
    live = [list(span[1:])]
    for n, (seed, rows) in enumerate(by_seed, 1):
        positive = [(a, b) for a, b, g in rows if min(g) >= 0]
        kept = continuous(
            [(max(a, c), min(b, d)) for a, b in live for c, d in positive if max(a, c) < min(b, d)]
        )
        if not kept:
            return [n, seed, live, continuous([(a, b) for a, b, g in rows if min(g) < 0])]
        live = kept
    return None


def panels(history):
    result = []
    for pos in range(0, len(history), 64):
        group = history[pos : pos + 64]
        by_world = {}
        for j, k in enumerate(WORLDS):
            pair = [h["paired"][j] for h in group]
            totals = list(map(sum, pair))
            first = totals.index(min(totals))
            by_world[k] = [
                sum(totals),
                totals[first],
                group[first]["seed"],
                sum(v < 0 for v in totals),
                list(map(min, pair)),
            ]
        result.append(by_world)
    return result


def source(har, immediate):
    check(len(NEW) == 512 and len(set(NEW + list(HISTORY))) == 776, "orders")
    old = json.loads(PARENT.read_bytes())
    sample = json.loads(immediate.read_bytes())
    check(old["tape"]["har"] == sample["har"] == digest(har), "source")
    seen = {t for s in HISTORY for t in sample["cells"][str(s)]["inputs"]}
    check(len(seen) == 5280, "older draws")
    spans = [(row["name"], a, b) for row in old["panels"] for a, b in row["survive"]]
    check(spans == [("254/gap_low", 3.6878113969464876, 3.7151774556139965)], "remaining region")
    return spans[0], seen


def verify(folder, immediate, har, report):
    protocol = digest(ROOT / "research/CUT_STRESS_PROTOCOL.md")
    meta = json.loads((folder / "groups.json").read_bytes())
    path = folder / "cuts.gz"
    span, seen = source(har, immediate)
    label, lo, hi = span
    mid = (lo + hi) / 2
    selected = [("point", label, mid)]
    data = read(har)[0]
    trail = hashlib.sha256()
    groups = []
    history = []
    columns = []
    paths = 0
    with gzip.open(path, "rb") as f:
        for seed, item in zip(NEW, meta["groups"], strict=True):
            events = defaultdict(lambda: [0, 0, 0, 0])
            base = [0, 0]
            paired = [[], []]
            tokens = []
            sizes = item["sizes"]
            check(len(sizes) == 40, "draws")
            for i, (x, y, ident) in enumerate(samples(data, seed)):
                check(ident not in seen, "reused order")
                seen.add(ident)
                tokens.append(ident)
                for j in range(2):
                    n = sizes[2 * i + j]
                    check(1 <= n < 100000, "size")
                    blob = f.read(n * 112)
                    check(len(blob) == n * 112, "length")
                    trail.update(blob)
                    paths += n
                    if j:
                        y[160:300] ^= 1
                        y[420:560] ^= 1
                    hits = int((nearest(x, y, 48) == y[60:]).sum())
                    base[j] += hits
                    mask = sum(int(z) << t for t, z in enumerate(y))
                    point = allocate(blob, [span], mask, j, [events], selected)["point"]
                    paired[j].append(point - hits)
            _, rows = sweep(span, events, base)
            check([v for a, b, v in rows if a <= mid < b] == [list(map(sum, paired))], "pooled midpoint")
            columns.append((seed, rows))
            groups.append(dict(seed=seed, orders=tokens, sizes=sizes))
            history.append(
                dict(seed=seed, paired=paired, controls=base, regions=[dict(name=label, span=[lo, hi])])
            )
        check(not f.read(1), "extra")
    parent = digest(PARENT)
    check(
        meta
        == dict(
            schema="tfcd.cut-stress-inputs.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/cut_elimination.c"),
            har=digest(har),
            groups=groups,
            archive=digest(path),
            trace=trail.hexdigest(),
        ),
        "input",
    )
    result = consolidate(span, columns)
    del result["focus_reject"]
    result["veto"] = first_veto(span, columns)
    expected = dict(
        schema="tfcd.cut-stress.v1",
        protocol=protocol,
        parent=parent,
        tape=meta,
        history=history,
        paths=paths,
        band=result,
        midpoint=mid,
        panels=panels(history),
    )
    check(json.loads(report.read_bytes()) == expected, "stress evidence")
    print(
        "Verified",
        len(seen),
        "distinct draws,",
        paths,
        "paths,",
        len(result["records"]),
        "bands and 20,480 paired scores.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "immediate", "har", "report"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
