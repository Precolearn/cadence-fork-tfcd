"""Count contextual moves and allocate changes to all six suppression orders."""

import argparse
import gzip
import json
from itertools import permutations
from pathlib import Path

from capacity_eval import cycle_times
from fault_eval import demand, save
from switch_cause_eval import ARMS, BASE, MASKS, PARENT, PLAN, tasks

from tfcd.artifacts import digest

FIELDS = ("correct", "first20", "rest", "holdout", "after_win", "after_loss")
NAMES = (*ARMS, "knn48", "knn64")
EARLY = {t for cut in (160, 300, 420, 560) for t in range(cut, cut + 20)}


def count(path, truth, target, flip):
    hits = [a == b for a, b in zip(path["action"], truth, strict=True)]
    total = sum(hits[60:])
    early = sum(hits[t] for t in EARLY) if flip else 0
    hold = sum(a == b for a, b in zip(path["hold"], target, strict=True))
    won = lost = 0
    if "context" in path:
        ctx = path["context"]
        for t in range(1, 680):
            if ctx[t] != ctx[t - 1]:
                if hits[t - 1]:
                    won += 1
                else:
                    lost += 1
    return [total, early, total - early, hold, won, lost]


def difference(before, after, truth, limit, guard):
    """First differing context, zero-based. A later action may or may not change."""
    x, y = before["context"], after["context"]
    a, b = before["action"], after["action"]
    demand(before["safe"] == after["safe"] and before["local"] == after["local"], "fallback")
    if x == y:
        demand(a == b, "different action before move")
        return -1
    t = next(i for i, (u, v) in enumerate(zip(x, y, strict=True)) if u != v)
    demand(t and a[:t] == b[:t] and y[t] == x[t - 1], "first move")
    if guard == "F":
        demand(len(set(x[:t])) == limit, "premature saturation")
    elif guard != "still":
        demand((a[t - 1] == truth[t - 1]) == (guard == "R"), "outcome")
    return t


def arm(size, subset):
    return size + "-" + ("".join(z for z in "RDF" if z in subset) or "base")


def edges(size):
    for mask in MASKS[:8]:
        old = "" if mask == "base" else mask
        for key in "RDF":
            if key not in old:
                yield arm(size, old), arm(size, old + key), key
    for key in MASKS[8:]:
        yield size + "-base", size + "-" + key, key


def allocation(scores, size):
    changes = {x: [] for x in "RDF"}
    for a, b, c in edges(size):
        if c in changes:
            changes[c].append(scores[b] - scores[a])
    share = dict.fromkeys("RDF", 0)
    for order in permutations("RDF"):
        keys = ""
        for key in order:
            share[key] += scores[arm(size, keys + key)] - scores[arm(size, keys)]
            keys += key
    demand(sum(share.values()) == 6 * (scores[size + "-RDF"] - scores[size + "-base"]), "allocation")
    return {k: [min(v), max(v), share[k]] for k, v in changes.items()}


def outcomes(cells, times):
    out = {}
    for a in ARMS:

        def diff(key, ref, name=a):
            return cells[key]["totals"][name][0] - cells[key]["totals"][ref][0]

        har = [diff(key, "knn48") for key in cells if not key.startswith(("margin/", "founders/"))]
        margin = [diff(key, "24-base") for key in cells if key.startswith("margin/")]
        n = cells["founders/reversing"]["totals"][a][0]
        fast = sum(t is not None and t <= 42 for t in times[a])
        demand(len(har) == 8 and len(margin) == 2 and len(times[a]) == 80, "gate coverage")
        out[a] = [sum(g >= 0 for g in har), sum(g >= 0 for g in margin), n, fast]
    return out


def score(folder):
    source = folder / "switches.gz"
    meta = json.loads((folder / "variants.json").read_bytes())
    demand(
        meta["protocol"] == PLAN and meta["prior"] == PARENT and meta["ledger"] == digest(source), "plan"
    )
    cells = {}
    times = {a: [] for a in NAMES}
    with gzip.open(source, "rt") as rows:
        for track, world in tasks():
            key = track + "/" + world
            trials = []
            logs = {a + ">" + b: [] for size in BASE for a, b, _ in edges(size)}
            for i in range(20):
                row = json.loads(next(rows))
                demand((row["track"], row["world"], row["index"]) == (track, world, i), "order")
                paths, y = row["paths"], row["truth"]
                demand(set(paths) == set(NAMES), "coverage")
                counts = {a: count(paths[a], y, row["target"], world == "reversing") for a in NAMES}
                trials.append(counts)
                for size in BASE:
                    demand(paths[size + "-still"]["context"] == "0" * 680, "immobile")
                    for a, b, c in edges(size):
                        logs[a + ">" + b].append(difference(paths[a], paths[b], y, 192 // int(size), c))
                if track == "founders":
                    for a in NAMES:
                        times[a].extend(cycle_times(paths[a]["action"], y))
            totals = {a: list(map(sum, zip(*(r[a] for r in trials), strict=True))) for a in NAMES}
            at = {s: allocation({a: v[0] for a, v in totals.items()}, s) for s in BASE}
            cells[key] = dict(totals=totals, rows=trials, moves=logs, contributions=at)
        demand(not rows.read(), "trailing data")
    gates = outcomes(cells, times)
    passed = [a for a, (h, m, n, t) in gates.items() if h == 8 and m == 2 and n >= 12152 and t == 80]
    return dict(
        schema="tfcd.switch-cause.v1",
        protocol=PLAN,
        prior=PARENT,
        trace=meta,
        fields=list(FIELDS),
        cells=cells,
        times=times,
        checks=gates,
        passed=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = score(args.folder)
    save(args.output, result)
    print(result["checks"])
