"""Bound one-shot context selection, then test twenty returned labels per recipient."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from frozen_context_eval import BASE, DRAWS_ALL, PARENT, PLAN, ROOT

from tfcd.artifacts import digest

FAMILIES = ("banks", "plus", "either")
REFS = ("knn48", "knn64", "recent24", "recent48", "recent64")
FIELDS = (
    "size",
    "settled",
    "previous",
    "ring",
    "teacher",
    "motor",
    "single",
    "single_h",
    "by_person",
    "by_person_h",
    "each",
    "each_h",
    *REFS,
)
ACTIONS = ("clean", "worst", "changed", "hurt", "risk", "fragile", "uncertain", "improved")
PROBES = 20


def bits(s):
    x = np.frombuffer(s.encode("ascii"), dtype=np.uint8) - 48
    demand(np.isin(x, [0, 1]).all(), "binary answers")
    return x


def selected(history):
    # Rows in priority order. One possible wrong report costs at most two wins.
    count = history.sum(axis=1)
    reply = np.column_stack([count, count[:, None] + 1 - 2 * history.astype(int)])
    best = reply.argmax(axis=0)
    return np.where(reply.max(axis=0) > reply[0] + 2, best, 0)


def adopt(good):
    pick = selected(good[:, :PROBES])
    scores = good[:, PROBES:].sum(axis=1)
    original = scores[0]
    now = scores[pick]
    ans = [
        now[0],
        now.min(),
        pick[0] != 0,
        now[0] < original,
        now.min() < original,
        np.any(pick != pick[0]),
        now.min() < now[0],
        now[0] > original,
    ]
    return dict(zip(ACTIONS, map(int, ans), strict=True))


def metrics(c, refs, mask):
    banks = c[:-1, mask]
    either = c[:, mask]
    return dict(
        size=int(mask.sum()),
        settled=int(banks[0].sum()),
        single=int(banks.sum(1).max()),
        single_h=int(either.sum(1).max()),
        each=int(banks.any(0).sum()),
        each_h=int(either.any(0).sum()),
        **{k: int(z[mask].sum()) for k, z in refs.items()},
    )


def trial(path, refs, y, who):
    end = path["end"]
    q = [bits(z) == y for z in path["banks"]]
    local = bits(path["reads"]["local"]) == y
    active = np.vstack([q[end], *[z for i, z in enumerate(q) if i != end], local])
    allrefs = {**refs, "previous": q[path["last"]]}
    allrefs.update({k: bits(z) == y for k, z in path["reads"].items() if k != "local"})
    mask = np.ones(len(y), dtype=bool)
    all_scores = metrics(active, allrefs, mask)
    tail = np.zeros_like(mask)
    people = {}
    upper = Counter()
    act = Counter()
    for pid in np.unique(who):
        ids = np.flatnonzero(who == pid)
        tail[ids[PROBES:]] = True
        best = active[:, ids].sum(axis=1)
        upper["by_person"] += int(best[:-1].max())
        upper["by_person_h"] += int(best.max())
        if len(ids) <= PROBES:
            people[str(pid)] = dict(observed=len(ids), size=0)
            continue
        scored = ids[PROBES:]
        best = active[:, scored].sum(axis=1)
        upper["tail"] += int(best[:-1].max())
        upper["tail_h"] += int(best.max())
        p = dict(
            observed=len(ids),
            size=len(scored),
            settled=int(best[0]),
            local=int(best[-1]),
            knn48=int(refs["knn48"][scored].sum()),
            knn64=int(refs["knn64"][scored].sum()),
        )
        for kind, choices in zip(
            FAMILIES,
            (active[:-1], np.vstack((active[0], active[-1], active[1:-1])), active[[0, -1]]),
            strict=True,
        ):
            result = adopt(choices[:, ids])
            p.update({kind + "_" + k: v for k, v in result.items()})
            act.update({kind + "_" + k: v for k, v in result.items()})
        people[str(pid)] = p
    all_scores.update(by_person=upper["by_person"], by_person_h=upper["by_person_h"])
    late = metrics(active, allrefs, tail)
    late.update(by_person=upper["tail"], by_person_h=upper["tail_h"])
    demand(set(all_scores) == set(late) == set(FIELDS), "fields")
    for a in (all_scores, late):
        for b in ("", "_h"):
            demand(
                a["settled"] <= a["single" + b] <= a["by_person" + b] <= a["each" + b] <= a["size"],
                "oracle bounds",
            )
    meta = dict(
        histories=1,
        one=int(len(q) == 1),
        move=int(end != path["last"]),
        missed=int(all_scores["single"] > all_scores["settled"]),
        banks=len(q),
        recipients=len(people),
        scored=sum(v["size"] > 0 for v in people.values()),
    )
    return dict(full=all_scores, tail=late, choices=dict(act), meta=meta), people


def sum_rows(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    return dict(c)


def summarize(rows, family, old):
    paths = []
    people = {}
    for i, row in enumerate(rows):
        y = bits(row["truth"])
        refs = {k: bits(row["refs"][k]) == y for k in REFS}
        values, persons = trial(row["paths"][family], refs, y, np.array(row["person"]))
        demand(
            values["full"]["settled"] == old[i][family + "-base"][3]
            and all(values["full"][k] == old[i][k][3] for k in REFS[:2]),
            "earlier scores",
        )
        for key, stats in persons.items():
            people.setdefault(key, Counter()).update(stats)
        paths.append(values)
    totals = {k: sum_rows(r[k] for r in paths) for k in ("full", "tail", "choices", "meta")}
    a = totals["full"]
    effects = dict(
        teacher_twice=a["teacher"] - a["ring"] + a["settled"] - a["motor"],
        motor_twice=a["motor"] - a["ring"] + a["settled"] - a["teacher"],
    )
    demand(sum(effects.values()) == 2 * (a["settled"] - a["ring"]), "offset attribution")
    totals["effects"] = effects
    totals["single_pass"] = a["single"] >= a["knn48"]
    totals["passed"] = {
        f: totals["choices"].get(f + "_worst", 0) >= totals["tail"]["knn48"]
        and totals["choices"].get(f + "_risk", 0) == 0
        and totals["meta"]["scored"] > 0
        for f in FAMILIES
    }
    return dict(
        totals=totals,
        people={k: dict(v) for k, v in people.items()},
        rows=[[r["full"][k] for k in FIELDS] for r in paths],
    )


def score(folder):
    prior = ROOT / "research/evidence/vote-offset.json"
    old = json.loads(prior.read_bytes())
    trace = json.loads((folder / "visible.json").read_bytes())
    source = folder / "contexts.gz"
    demand(
        digest(prior) == PARENT == trace["parent"]
        and old["trace"]["ledger"] == trace["origin"]
        and digest(source) == trace["ledger"]
        and digest(ROOT / "research/FROZEN_CONTEXT_PROTOCOL.md") == PLAN == trace["protocol"],
        "sources",
    )
    cells = {}
    with gzip.open(source, "rt") as stream:
        for task in DRAWS_ALL:
            for world in ("reversing", "fixed"):
                tag = task + "/" + world
                block = [json.loads(next(stream)) for _ in range(20)]
                demand(
                    all(
                        (r["index"], r["track"], r["world"]) == (i, task, world)
                        for i, r in enumerate(block)
                    ),
                    "row order",
                )
                cells[tag] = {name: summarize(block, name, old["cells"][tag]["rows"]) for name in BASE}
                m = cells[tag]["dual64"]["totals"]
                print(
                    tag,
                    *[m["full"][f] for f in ("settled", "single", "by_person", "each", "knn48")],
                    m["passed"],
                    flush=True,
                )
        demand(not stream.read(), "leftover rows")
    return dict(
        schema="tfcd.frozen-context.v1",
        protocol=PLAN,
        parent=PARENT,
        inputs=trace,
        fields=list(FIELDS),
        primary="dual64",
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, score(args.folder))
