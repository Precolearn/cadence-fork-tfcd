"""Verify all 30 role shifts, two-supplier contrasts and paired receivers by a separate replay."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_balanced_origin import FIELDS, rebuild, reconstruct
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_issued_history import alternate
from rotating_source_draw import BASES

from tfcd.artifacts import digest, fixture

ORIGIN = 2027040101
COLUMNS = ["over_R", "over_G", "over_Z", "over_U", "extra_alignment"]


def layout(data):
    people = np.zeros(30, dtype=int)
    selected = np.zeros(30, dtype=bool)
    selected[[0, 3, 4, 8, 11, 12, 16, 22, 23]] = True
    people[selected] = np.unique(data[1][2])
    people[~selected] = np.unique(data[0][2])
    schedule = []
    for table in BASES:
        matrix = np.asarray([list(row) for row in table], int)
        schedule.extend(np.roll(matrix, shift, axis=1).T.ravel() for shift in range(10))
    plan = np.array(schedule)
    for k, n in enumerate([3, 3, 3, 1]):
        check(np.all((plan == k).reshape(3, 10, 30).sum(1) == n), "loads")
    table = [[people[line == k].tolist() for k in range(4)] for line in plan]
    visits = []
    for a in range(3):
        for b in range(3):
            if a != b:
                pairs = (plan == a).astype(int).T @ (plan == b).astype(int)
                visits.extend(pairs[~np.eye(30, dtype=bool)].tolist())
    hist = Counter(visits)
    check(hist == {1: 400, 2: 1780, 3: 1840, 4: 900, 5: 300}, "role coverage")
    counts = Counter(int(np.count_nonzero(row[selected] == k)) for row in plan for k in range(3))
    check(counts == {1: 13, 2: 19, 3: 40, 4: 18}, "original test share")
    return (
        people.tolist(),
        table,
        [list(z) for z in sorted(hist.items())],
        [list(z) for z in sorted(counts.items())],
    )


def gaps(rows):
    values = {}
    for label in ("D", "E"):
        pieces = []
        for row in rows:
            book = row["arms"]
            a, b, z, u, v = [
                book[key][0] for key in (f"{label}/RP", f"{label}/G", f"{label}/Z", "U/RP", "U/G")
            ]
            pieces.append([a, a - b, a - z, a - u, (a - u) - (b - v)])
        values[label] = list(map(sum, zip(*pieces, strict=True)))
    return values


def verdict(seats, assignments, entries):
    units = []
    for f, row in enumerate(assignments):
        for off, k in enumerate(("D", "E")):
            units.append((f // 10, k, set(row[0] + row[off + 1]), entries[f][k]))

    def net(subset):
        return [sum(b[i] for b in subset) for i in range(5)]

    folds = [net([v for f, _, _, v in units if f == k]) for k in range(3)]
    omitted = {}
    for p in sorted(seats):
        rows = [v for _, _, q, v in units if p not in q]
        check(len(rows) == 24, "leave-out")
        omitted[str(p)] = net(rows)
    a, b = (net([v for _, n, _, v in units if n == key]) for key in ("D", "E"))
    total = net([a, b])
    check(net(list(omitted.values())) == [12 * t for t in total], "repeated panels")
    return dict(
        total=total,
        gap=[x - y for x, y in zip(a, b, strict=True)],
        batches=folds,
        excluded=omitted,
        passed=all(min(row) > 0 for row in [*folds, *omitted.values()]),
    )


def audit(har):
    raw = read(har)
    seats, assignments, coverage, mix = layout(raw)
    group = [np.concatenate(items) for items in zip(*raw, strict=True)]
    data = (group, group)
    models = fixture()[0]
    records = {}
    summary = {}
    with TemporaryDirectory() as work:
        lib = alternate(Path(work))
        for i, allocation in enumerate(assignments):
            packets = reconstruct(data, i, allocation[:3], ORIGIN)
            for w in ("fixed", "all"):
                rows = [
                    rebuild(lib, models[(i * 9 + k) % 20], data, packet, ORIGIN + 9 * i + k, w)
                    for k, packet in enumerate(packets)
                ]
                records[f"{w}/{i}"] = dict(rows=rows, contrasts=gaps(rows))
            print(i, flush=True)
    for w in ("fixed", "all"):
        summary[w] = verdict(seats, assignments, [records[f"{w}/{i}"]["contrasts"] for i in range(30)])
    return dict(
        schema="tfcd.rotating-source.v1",
        protocol=digest(ROOT / "research/ROTATING_SOURCE_PROTOCOL.md"),
        parent=digest(ROOT / "research/evidence/balanced-origin.json"),
        har=digest(har),
        sampler=digest(ROOT / "tools/rotating_source_draw.py"),
        fields=FIELDS,
        definitions=COLUMNS,
        seats=seats,
        assignments=assignments,
        coverage=coverage,
        mix=mix,
        cells=records,
        summary=summary,
        passed=summary["fixed"]["passed"] and summary["all"]["passed"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    checked = audit(a.har)
    saved = json.loads(a.report.read_bytes())
    for key, row in checked["cells"].items():
        check(row == saved["cells"][key], key)
    check(checked == saved, "study")
    print(
        "Verified 5,220 directed assignments, 15,120 native paths and all thirty omission checks in both worlds."
    )
