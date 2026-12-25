"""Price each of four uses of the same vote offset in all twenty-four orders."""

import argparse
import gzip
import json
from itertools import permutations
from pathlib import Path

from capacity_eval import cycle_times
from fault_eval import demand, save
from switch_cause_scores import FIELDS, count
from vote_offset_eval import ARMS, BASE, MASKS, PARENT, PLAN, SITES, tasks

from tfcd.artifacts import digest

NAMES = (*ARMS, "knn48", "knn64")


def arm(family, sites):
    suffix = "".join(x for x in SITES if x in sites)
    return family + "-" + (suffix or "base")


def edges():
    for k in BASE:
        for m in MASKS[1:]:
            for site in m:
                yield arm(k, m.replace(site, "")), arm(k, m), site


def first(left, right):
    if left == right:
        return -1
    return next(t for t, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)


def contrast(a, b, site):
    moved = first(a["context"] + str(a["final"]), b["context"] + str(b["final"]))
    changed = first(a["action"], b["action"])
    if site == "A" and changed >= 0:
        demand(0 <= moved <= changed, "causality")
    return [moved, changed]


def contributions(table, k):
    diff = dict.fromkeys(SITES, 0)
    for order in permutations(SITES):
        prior = table[arm(k, "")][0]
        for i, letter in enumerate(order):
            score = table[arm(k, order[: i + 1])][0]
            diff[letter] += score - prior
            prior = score
    demand(sum(diff.values()) == 24 * (table[arm(k, SITES)][0] - table[arm(k, "")][0]), "decomposition")
    return diff


def qualifies(cells, times):
    checks = {}
    for a in ARMS:
        metrics = [0, 0, 0]
        for key, cell in cells.items():
            scores = cell["totals"]
            if key.startswith("founders/"):
                continue
            pos = 2 if key.startswith("margin/") else int(key.startswith("check"))
            metrics[pos] += int(scores[a][0] >= scores["native-base" if pos == 2 else "knn48"][0])
        n = cells["founders/reversing"]["totals"][a][0]
        fast = sum(t is not None and t <= 42 for t in times[a])
        checks[a] = [*metrics, n, fast]
    return checks


def score(folder):
    trace = folder / "offsets.gz"
    meta = json.loads((folder / "variants.json").read_bytes())
    demand(
        meta["protocol"] == PLAN and meta["prior"] == PARENT and digest(trace) == meta["ledger"],
        "sources",
    )
    times = {a: [] for a in NAMES}
    cells = {}
    with gzip.open(trace, "rt") as stream:
        for track, world in tasks():
            key = track + "/" + world
            trials = []
            logs = {a + ">" + b: [] for a, b, _ in edges()}
            for i in range(20):
                row = json.loads(next(stream))
                demand((row["track"], row["world"], row["index"]) == (track, world, i), "order")
                paths, y = row["paths"], row["truth"]
                demand(set(paths) == set(NAMES), "arms")
                trials.append({a: count(paths[a], y, row["target"], world == "reversing") for a in NAMES})
                for a, b, site in edges():
                    logs[a + ">" + b].append(contrast(paths[a], paths[b], site))
                if track == "founders":
                    for a in NAMES:
                        times[a].extend(cycle_times(paths[a]["action"], y))
            totals = {a: list(map(sum, zip(*(r[a] for r in trials), strict=True))) for a in NAMES}
            by_role = {k: contributions(totals, k) for k in BASE}
            cells[key] = dict(totals=totals, rows=trials, moves=logs, units24=by_role)
        demand(not stream.read(), "trailing rows")
    checks = qualifies(cells, times)
    passed = sorted(
        a for a, (h, b, m, n, t) in checks.items() if (h, b, m, t) == (8, 4, 2, 80) and n >= 12152
    )
    return dict(
        schema="tfcd.vote-offset.v1",
        protocol=PLAN,
        prior=PARENT,
        primary="native-CAWU",
        trace=meta,
        fields=list(FIELDS),
        cells=cells,
        times=times,
        checks=checks,
        passed=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = score(args.folder)
    save(args.output, result)
    print("Main", result["checks"][result["primary"]], "passed", result["passed"])
