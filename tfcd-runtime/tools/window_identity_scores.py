"""Attribute paired phone decision changes, counting shifts in the imposed labels separately."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import calibration_eval as calibration
import handset_eval as phone
import locality_eval
import numpy as np
import projected_route
import scope_eval
import witness_route_eval
from fault_eval import demand
from window_identity_eval import PLAN, ROOT, SHA, STUDIES

from tfcd.artifacts import digest, write

SELECTION = {
    "handset": ("scoped", "action"),
    "calibration": ("scoped", "action"),
    "witness-route": ("route", "pick"),
    "locality": ("region", "pick"),
    "projection": ("projection", "pick"),
}


def group(name, row):
    if name == "handset":
        return "ordered" if row["repeat"] == 32 else "shuffled"
    if name == "calibration":
        return row["order"] + "/" + row["start"]
    return "5/" + row["arm"]


def count(name, row, fixed, groups):
    cell = groups.setdefault(group(name, row), {}).setdefault(row["world"], {})
    if name in ("handset", "calibration"):
        scope_eval.score(row, cell, fixed)
        if name == "handset":
            phone.summarize(row, cell)
        else:
            calibration.diagnose(row, cell)
    elif name == "witness-route":
        witness_route_eval.score(row, cell)
    elif name == "locality":
        locality_eval.score(row, cell)
    else:
        projected_route.score(row, cell)


def grade(name, groups):
    if name == "handset":
        return phone.report(groups["shuffled"])
    if name == "calibration":
        results = {}
        for source in ("personal", "limited"):
            passed = {}
            for order in ("ordered", "shuffled"):
                g = groups[order + "/both"]
                fixed = g["fixed"][source]
                rev = g["reverse"][source]
                passed[order] = (
                    fixed["steps"] / (336 * 72) <= 0.02 and min(rev["early"], rev["clear"]) / 336 >= 0.90
                )
            results[source] = dict(orders=passed, passed=all(passed.values()))
        return results
    if name == "witness-route":
        return {k: witness_route_eval.summarize(v) for k, v in groups.items()}
    return {"5/survey": locality_eval.summarize(groups["5/survey"], projection=name == "projection")}


def fields(name, row):
    a, b = SELECTION[name]
    return np.asarray(
        [
            row["truth"],
            row["reported"],
            row[a][b],
            row["local"],
            row["candidate"],
            row["scoped"]["flag"],
            row["native"],
        ],
        dtype=int,
    )[:, 16:]


def paired(name, before, after):
    for key in ("person", "repeat", "pick", "world", "warm", "arm", "order", "start", "cuts"):
        demand(before.get(key) == after.get(key), "changed cohort: " + key)
    demand(before["warm"] == 16 and len(before["pick"]) == len(set(before["pick"])) == 88, "draw")
    a, b = fields(name, before), fields(name, after)
    demand(
        a.shape == b.shape == (7, 72) and np.all((a == 0) | (a == 1)) and np.all((b == 0) | (b == 1)),
        "binary",
    )
    changes = (a != b).sum(1).tolist()
    stable = before["truth"] == after["truth"] and before["reported"] == after["reported"]

    def scores(x):
        y, _, decision, h, c, flag, native = x
        return [int(v.sum()) for v in (decision == y, h == y, c == y, flag, decision != h, native == y)]

    x, z = scores(a), scores(b)
    return [1, *x, *z, *changes, int(stable), x[0] if stable else 0, z[0] if stable else 0]


def summarise(name, folder, info):
    ref = ROOT / "research/evidence" / (name + ".json")
    demand(digest(ref) == info["prior"], "baseline")
    old = json.loads(ref.read_bytes())
    registries = [{}, {}]
    traces = [hashlib.sha256(), hashlib.sha256()]
    grouped = {}
    n = 0
    fixed = None
    with gzip.open(folder / (name + ".jsonl.gz")) as events:
        for raw in events:
            other = events.readline()
            demand(other, "unpaired")
            traces[0].update(raw)
            traces[1].update(other)
            rows = [json.loads(raw), json.loads(other)]
            if rows[0]["world"] == "fixed":
                fixed = rows
            demand(fixed is not None, "missing base")
            for idx, r in enumerate(rows):
                count(name, r, fixed[idx], registries[idx])
            bucket = grouped.setdefault(group(name, rows[0]), {}).setdefault(rows[0]["world"], Counter())
            bucket.update(dict(enumerate(paired(name, *rows))))
            n += 1
    demand(
        n == info["pairs"] and [t.hexdigest() for t in traces] == [info["whole"], info["once"]], "traces"
    )
    if name in ("handset", "calibration"):
        demand(old["trace"] == info["whole"], "unmatched original")
    compare = {
        k: v for k, v in old["groups"].items() if name in ("handset", "calibration") or k.startswith("5/")
    }
    demand(json.loads(json.dumps(registries[0])) == compare, "historical statistics " + name)
    original = grade(name, registries[0])
    expected = old if name == "handset" else old["checks"]
    demand(all(v == expected[k] for k, v in original.items()), "historical screens")
    groups = {k: {w: [v[i] for i in range(23)] for w, v in cells.items()} for k, cells in grouped.items()}
    return dict(whole=original, once=grade(name, registries[1]), groups=groups)


def score(folder):
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        trace["protocol"] == PLAN == digest(ROOT / "research/WINDOW_IDENTITY_PROTOCOL.md")
        and trace["source"] == SHA,
        "protocol",
    )
    studies = {}
    for name in STUDIES:
        studies[name] = summarise(name, folder, trace["streams"][name])
        print("Reproduced", name, flush=True)
    return dict(schema="tfcd.window-identity.v1", protocol=PLAN, trace=trace, studies=studies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    write(args.folder / "window-identity.json", score(args.folder))
