"""Blind transition transfer. Only the critic can read hidden states and transition tables."""

import argparse
import copy
import json
import random
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from tfcd.apparatus import STATES, Device
from tfcd.atlas import PREFIX, Conflict, Learner, align, corresponding
from tfcd.continuity import Reserved
from tfcd.journal import initialize, journal
from tfcd.maps import freeze, thaw
from tfcd.trace import ensure

LABEL = "晨霧"


def inspect(graph, plant):
    # External critic. Observation order, sensors and button indices need not correspond.
    true_to_local = {}
    for i, row in enumerate(plant.values):
        try:
            true_to_local[i] = graph.locate(row)
        except Conflict:
            continue
    local_to_true = {v: k for k, v in true_to_local.items()}
    ensure(len(graph) == len(local_to_true) == len(true_to_local), "sensor aliases")
    for i, edges in enumerate(graph.edges):
        for k, end in enumerate(edges):
            if end >= 0:
                ensure(plant.links[local_to_true[i], k] == local_to_true[end], "invented transition")
    if graph.complete:
        ensure(len(graph) == STATES, "closed proper subset")
    return local_to_true


def explore(owner, dev, seed, side):
    gate = Reserved(owner, PREFIX, seed=seed, null_windows=True)
    try:
        a = Learner.listen(gate, dev.read(), dev.tap)
    except Conflict as e:
        return None, dict(status="conflict", conflict=str(e), prefix=gate.used, extra=0)
    before = asdict(a.graph.coverage)
    report = dict(prefix=a.prefix, before=before, extra=0, status="no_evidence")
    if not a.authorized:
        return None, report
    platform = copy.deepcopy(dev)
    control = copy.deepcopy(a)
    rng = random.Random(seed * 1000 + side)
    a.survey(dev.tap)
    for _ in range(a.steps):
        k = rng.randrange(4)
        control.move(k, platform.tap(k))
    for tag, m, p in (("active", a, dev), ("uniform", control, platform)):
        inspect(m.graph, p)
        seen = asdict(m.graph.coverage)
        report[tag] = {field: v - before[field] for field, v in seen.items()}
        report[tag]["complete"] = int(m.graph.complete)
    report.update(extra=a.steps, status="complete" if a.graph.complete else "partial")
    return (a if a.graph.complete else None), report


def transfer(folder, kind, seed):
    base = folder / (str(seed) + kind)
    initialize(base)
    a = Device(seed, 0, kind)
    b = Device(seed, 1, kind)
    doc = dict(seed=seed, cases=STATES, status="incomplete", queries=0)
    with journal(base) as store:
        left, doc["left"] = explore(store, a, seed, 0)
        if left:
            doc["stored"] = freeze(store, left.graph, LABEL, left.prefix + left.steps)
            doc["bytes"] = len(store.current.encode())
    with journal(base) as store:
        if left:
            ensure(store.current.digest == doc["stored"], "storage changed")
            source = thaw(store, LABEL)
            ensure(source.pack() == left.graph.pack(), "restore changed a link")
        right, doc["right"] = explore(store, b, seed, 1)
    if not left or not right:
        return doc
    target = right.graph
    hypotheses = align(source, target)
    source_ids = inspect(source, a)
    target_ids = inspect(target, b)
    src_start = {v: k for k, v in source_ids.items()}[b.at]
    doc.update(status="compared", hypotheses=len(hypotheses), queries=len(source))
    c = Counter(answered=0, reached=0, wrong=0, ambiguous=0, incompatible=0, old_keys=0, same_index=0)
    for root in range(len(source)):
        c["same_index"] += int(source_ids[root] == target_ids[root])
        pos = b.at
        for key in source.route(src_start, root):
            pos = int(b.links[pos, key])
        c["old_keys"] += int(source_ids[root] == pos)
        end = corresponding(hypotheses, root)
        if end is None:
            c["ambiguous" if hypotheses else "incompatible"] += 1
            continue
        c["answered"] += 1
        trial = copy.deepcopy(b)
        here = right.at
        valid = True
        for key in target.route(here, end):
            obs = trial.tap(key)
            here = target.edges[here][key]
            valid = valid and target.locate(obs) == here
        hit = valid and trial.at == source_ids[root] and kind == "paired"
        c["reached"] += int(hit)
        c["wrong"] += int(not hit)
    doc["result"] = dict(c)
    return doc


def run():
    summary = {}
    with tempfile.TemporaryDirectory() as td:
        for kind in ("paired", "altered", "symmetric"):
            rows = [transfer(Path(td), kind, seed) for seed in range(200, 220)]
            counts = Counter()
            sides = [r[side] for r in rows for side in ("left", "right")]
            for r in rows:
                counts.update(r.get("result", {}))
            counts.update(
                cases=STATES * len(rows),
                queries=sum(r["queries"] for r in rows),
                prefix=sum(s["prefix"] for s in sides),
                extra=sum(s["extra"] for s in sides),
            )
            coverage = {}
            for mode in ("active", "uniform"):
                extra = Counter()
                for s in sides:
                    extra.update(s.get(mode, {}))
                coverage[mode] = dict(extra)
            summary[kind] = dict(
                totals=dict(counts),
                coverage=coverage,
                status=dict(Counter(s["status"] for s in sides)),
                rows=rows,
            )
            print(kind, dict(counts), coverage, summary[kind]["status"], flush=True)
        movie = []
        for seed in range(200, 220):
            root = Path(td) / ("movie" + str(seed))
            initialize(root)
            with journal(root) as store:
                _, result = explore(store, Device(seed, 1, "movie"), seed, 1)
                movie.append(result)
        summary["movie"] = dict(
            trials=len(movie), authorized=sum(s["extra"] > 0 for s in movie), rows=movie
        )
    return dict(
        schema="tfcd.atlas.v1",
        protocol="research/ATLAS_PROTOCOL.md",
        seeds=list(range(200, 220)),
        randomness="OS",
        **summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report = run()
    with args.output.open("x") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print("movie", report["movie"]["authorized"])
