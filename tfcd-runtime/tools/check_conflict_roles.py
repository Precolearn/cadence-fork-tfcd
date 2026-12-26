"""Audit the eight role controls by site identifiers and paired finite differences."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from check_context_lock import ROOT, check
from check_impulse_limit import FIELDS, inspect, verify_trajectory
from check_margin_grid import classify
from check_roles_immediate import BASES, FRESH, GRID, MODES, PROTOCOL, plain

from tfcd.artifacts import digest, fixture


def count_by_column(rows):
    return list(map(sum, zip(*rows, strict=True)))


def differences(rows):
    pairs = {}
    for a, b in combinations(MODES, 2):
        if sum(u != v for u, v in zip(a, b, strict=True)) == 1:
            pairs[a + "-" + b] = [v - u for u, v in zip(rows[a], rows[b], strict=True)]
    check(len(pairs) == 12, "edge count")
    weights = {"W": [0], "I": [1], "S": [2], "WI": [0, 1], "IS": [1, 2], "WS": [0, 2], "WIS": [0, 1, 2]}
    effects = {}
    for letters, axes in weights.items():
        axis = axes[0]
        signed = []
        for name, row in pairs.items():
            low, high = name.split("-")
            if high[axis] != low[axis]:
                factor = (-1) ** sum(high[i] == "L" for i in axes[1:])
                signed.append([factor * v for v in row])
        check(len(signed) == 4, "opposite edges")
        effects[letters] = count_by_column(signed)
    return dict(values=rows, effects=effects, edges=pairs)


def now_report(record):
    stats = {k: {} for k in MODES}
    effects = {}
    for w in ["fixed", "reversing"]:
        for group, starts in [("known", BASES), ("new", FRESH)]:
            label = w + "/" + group
            table = {}
            for key in MODES:
                rows = [record["cells"][str(s)][w] for s in starts]
                values = [r["arm"][key][:3] for r in rows]
                table[key] = count_by_column(values)
                margins = {}
                for name in ["K48", "K96"]:
                    deltas = [r["arm"][key][0] - r["base"][name] for r in rows]
                    least = min(deltas)
                    margins[name] = [
                        sum(deltas),
                        least,
                        sum(v < 0 for v in deltas),
                        starts[deltas.index(least)],
                    ]
                stats[key][label] = margins
            effects[label] = differences(table)
    return stats, effects


def address_counts(history, panels):
    active = {k: set(history[k]) for k in MODES}
    shared = set.intersection(*active.values())
    rows = {}
    for key in MODES:
        sites = history[key]
        rows[key] = [
            sum(q["failed"] == 0 for q in panels[key]["rows"]),
            panels[key]["clean"][1],
            panels[key]["clean"][4],
            len(shared),
            sum(sites[q][0] for q in shared),
            sum(sites[q][1] for q in shared),
            sum(sites[q][3] for q in shared),
            len(active[key] - shared),
            sum(sites[q][0] for q in active[key] - shared),
        ]
    common = differences({k: v[:7] for k, v in rows.items()})
    paired = {}
    for name in common["edges"]:
        a, b = name.split("-")
        old, new = history[a], history[b]
        both = active[a] & active[b]
        x = active[a] - both
        y = active[b] - both
        paired[name] = [
            len(both),
            sum(old[q][0] and not new[q][0] for q in both),
            sum(not old[q][0] and new[q][0] for q in both),
            len(x),
            sum(old[q][0] for q in x),
            len(y),
            sum(new[q][0] for q in y),
            sum(new[q][1] - old[q][1] for q in both),
            sum(new[q][3] - old[q][3] for q in both),
        ]
    return dict(counts=rows, equal=common, paired=paired)


def evaluate(margins, panels):
    valid = []
    results = {}
    for k in MODES:
        good = [all(b[key][2] == 0 for b in margins[k].values()) for key in ("K48", "K96")]
        phases = [panels[f"{k}/{p}"]["failed"] == 0 for p in range(4)]
        passed = all(phases) and good[0]
        if passed:
            valid.append(k)
        results[k] = dict(immediate=good[0], delayed=phases, joint=passed, strong=passed and good[1])
    return dict(arms=results, primary="HHL" in valid, passing=valid)


def verify(folder, immediate, result, workers):
    check(1 <= workers <= 8, "workers")
    tape = json.loads((folder / "roles.json").read_bytes())
    models, x, y = fixture()
    trace = hashlib.sha256()
    panels = {}
    sizes = {}
    count = 0
    slow = []
    with TemporaryDirectory() as out:
        libs = {key: plain(Path(out), key) for key in MODES}
        full = json.loads(immediate.read_bytes())
        with (
            gzip.open(folder / "grid.gz", "rb") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            history = {}
            for key in MODES:
                tag = "10/101" if key[-1] == "H" else "2/101"
                for phase in range(4):
                    label = f"{key}/{phase}"
                    sites = history[label] = {}
                    sizes[label] = []
                    rows = []
                    jobs = []
                    for i in range(20):
                        first = stream.read(850)
                        n = sum(b.bit_count() for b in first[85:170])
                        raw = first + stream.read(850 * n)
                        sizes[label].append(n)
                        trace.update(raw)
                        hold = x[(i + 10) % 20]
                        row, group, tests = inspect(raw, i, phase, y[i], hold[:, 1] > hold[:, 0])
                        check(row == result["delayed"][label]["rows"][i], label + str(i))
                        rows.append(row)
                        for site, value in group.items():
                            if site >= 0:
                                sites[i, site] = value
                        for block, bad in tests:
                            jobs.append(
                                pool.submit(
                                    verify_trajectory,
                                    (tag, libs[key], models[i], x[i], hold, block, bad),
                                    classify,
                                )
                            )
                    count += sum(j.result() for j in jobs)
                    totals = {}
                    for k in ("fault", "clean"):
                        totals[k] = list(map(sum, zip(*(r[k] for r in rows), strict=True)))
                    for k in ("robust", "sustained", "slowest", "never", "loss", "failed"):
                        func = max if k in ("slowest", "loss") else sum
                        totals[k] = func(r[k] for r in rows)
                    panels[label] = dict(
                        **totals,
                        passed=all(r["sustained"] == 4 and r["loss"] == 0 for r in rows),
                        rows=rows,
                    )
                    check(panels[label] == result["delayed"][label], label)
                    print(label, count, flush=True)
            check(count == 1280 and not stream.read(1), "completion")
            for p in range(4):
                slow.append(
                    address_counts(
                        {k: history[f"{k}/{p}"] for k in MODES}, {k: panels[f"{k}/{p}"] for k in MODES}
                    )
                )
    protocol = digest(PROTOCOL)
    parent = digest(GRID)
    check(
        tape
        == dict(
            schema="tfcd.roles-tape.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/impulse_limit.c"),
            trace=trace.hexdigest(),
            archive=digest(folder / "grid.gz"),
            counts=sizes,
        ),
        "tape",
    )
    anchor = json.loads(GRID.read_bytes())["delayed"]
    for k, prior in [("LLL", "2/101"), ("HHH", "10/101")]:
        for phase in range(4):
            check(panels[f"{k}/{phase}"] == anchor[f"{prior}/{phase}"], "baseline")
    margins, effects = now_report(full)
    check(
        result
        == dict(
            schema="tfcd.conflict-roles.v1",
            protocol=protocol,
            parent=parent,
            order=MODES,
            har=full["har"],
            immediate=digest(immediate),
            now=full,
            margins=margins,
            now_effects=effects,
            tape=tape,
            fields=FIELDS,
            comparisons=[
                "common",
                "improved",
                "regressed",
                "lost_sites",
                "lost_failed",
                "added_sites",
                "added_failed",
                "delta_correct",
                "delta_hold",
            ],
            intersection=[
                "passed_families",
                "clean_correct",
                "clean_held",
                "shared_sites",
                "shared_failed",
                "shared_correct",
                "shared_held",
                "other_sites",
                "other_failed",
            ],
            delayed=panels,
            late_effects=slow,
            gates=evaluate(margins, panels),
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("immediate", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, opt.immediate, json.loads(opt.report.read_bytes()), opt.workers)
    print(
        "Verified sealed checkpoint controls, adaptive schedules and 1,280 independent delayed API replays."
    )
