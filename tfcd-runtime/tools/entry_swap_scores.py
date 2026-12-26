"""Decompose the effect of extending a frozen prefix by a single write decision."""

import argparse
import gzip
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_context_lock import votes
from cut_elimination_eval import draws
from entry_swap_eval import CODE, FOLLOW, KEYS, ORDERS, PLAN, PRIOR, STRESS, scope
from fault_eval import demand, save
from live_context_eval import train_data

from tfcd.artifacts import digest

EDGES = (60, 160, 300, 420, 560, 680)
WORLDS = ("fixed", "reversing")
PAIRS = tuple(pair for i in (0, 1, 2, 4) for pair in ((3, i), (i, 3)))
FIELDS = ["step", "address", "insert", "first", "changed", "rescued", "harmed", "net"]


def hits(mask):
    return [int(mask[a:b].sum()) for a, b in pairwise(EDGES)]


def read_actions(tape):
    bits = np.unpackbits(np.frombuffer(tape.read(85), "u1"), bitorder="little")
    demand(len(bits) == 680, "short actions")
    return bits


def indices(contrast):
    changes = set(np.nonzero(contrast)[0].tolist())
    other = np.flatnonzero(~contrast)
    if len(other):
        changes.update(int(other[j]) for j in (0, len(other) // 2, -1))
    return sorted(changes)


def effect(j, location, added, before, after, y):
    delta = before != after
    demand(0 <= j < 679 and not delta[: j + 1].any(), "prefix already changed")
    rescued = hits(delta & (after == y))
    harmed = hits(delta & (before == y))
    first = int(delta.argmax()) if delta.any() else -1
    return [j, location, int(added), first, int(delta.sum()), rescued, harmed, sum(rescued) - sum(harmed)]


def chain(tape, donor, target, actions, flags, y):
    stamp = flags[donor]
    left = (stamp >> (4 + donor)) & 1
    right = (stamp >> (4 + target)) & 1
    diff = left != right
    events = []
    controls = []
    current = actions[target]
    for j in indices(diff):
        demand(tape.read(2) == (j + 1).to_bytes(2, "little"), "prefix length")
        next_path = read_actions(tape)
        demand(np.array_equal(next_path[: j + 1], actions[donor][: j + 1]), "prefix origin")
        if diff[j]:
            slot = int(stamp[j] & 15)
            demand(slot in (1, 2), "write location")
            events.append(effect(j, slot, left[j], current, next_path, y))
        else:
            controls.append(j)
            demand(np.array_equal(current, next_path), "identical decision")
        current = next_path
    demand(np.array_equal(current, actions[donor]), "terminal")
    expected = np.array(hits(current == y)) - hits(actions[target] == y)
    differences = [np.asarray(v[5]) - v[6] for v in events]
    combined = sum(differences, np.zeros(5, int))
    demand(np.array_equal(expected, combined), "telescoping")
    return dict(changes=events, same=controls, segments=combined.tolist())


def observe(raw, y, k):
    tape = io.BytesIO(raw)
    actions = []
    flags = []
    for _ in KEYS:
        a = read_actions(tape)
        cells = np.frombuffer(tape.read(1358), "<u2")
        demand(len(cells) == 679 and np.all(cells < 512), "cells")
        demand(np.array_equal((cells >> 3) & 1, a[:-1] == y[:-1]), "reward")
        actions.append(a)
        flags.append(cells)
    histories = [chain(tape, u, v, actions, flags, y) for u, v in PAIRS]
    demand(not tape.read(1), "surplus")
    return dict(segments=[hits(p == y) for p in [k, *actions]], directions=histories)


def summary(records):
    data = []
    for j, _ in enumerate(PAIRS):
        rows = [p["directions"][j] for p in records]
        changes = [(i, v) for i, r in enumerate(rows) for v in r["changes"]]
        v = [s[-1] for _, s in changes]
        low = min(v, default=None)
        high = max(v, default=None)
        extremes = (
            [] if not v else [[changes[v.index(x)][0], changes[v.index(x)][1][0], x] for x in (low, high)]
        )
        data.append(
            dict(
                same=sum(len(row["same"]) for row in rows),
                outcomes=[sum(x < 0 for x in v), v.count(0), sum(x > 0 for x in v)],
                extremes=extremes,
                net=sum(v),
                identical=sum(s[4] == 0 for _, s in changes),
            )
        )
    return data


def score(folder, har, immediate):
    points = scope(har)
    prior = json.loads(PRIOR.read_bytes())
    draws_now = json.loads(immediate.read_bytes())
    stress = json.loads(PRIOR.with_name("cut-stress.json").read_bytes())
    demand(prior["immediate"] == digest(immediate) and draws_now["har"] == digest(har), "previous draws")
    meta = json.loads((folder / "groups.json").read_bytes())
    path = folder / "swaps.gz"
    demand(
        meta
        == dict(
            schema="tfcd.entry-swap-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            follow=FOLLOW,
            stress=STRESS,
            har=digest(har),
            points=points,
            archive=digest(path),
            trace=meta["trace"],
            groups=meta["groups"],
        ),
        "source",
    )
    data = train_data(har)[0][:2]
    panels = []
    trace = hashlib.sha256()
    count = 0
    with gzip.open(path, "rb") as stream:
        for seed, group in zip(ORDERS, meta["groups"], strict=True):
            previous = draws_now["cells"].get(str(seed))
            target = next((q for q in stress["history"] if q["seed"] == seed), None)
            demand((previous is None) != (target is None), "origin")
            original = (
                previous["inputs"]
                if previous
                else next(g["orders"] for g in stress["tape"]["groups"] if g["seed"] == seed)
            )
            demand(group["seed"] == seed and group["inputs"] == original, "order")
            logs = {w: [] for w in WORLDS}
            for j, ((payload, y, token), size) in enumerate(
                zip(draws(data, seed), group["sizes"], strict=True)
            ):
                person, world = divmod(j, 2)
                name = WORLDS[world]
                demand(
                    original[person] == token
                    and 7215 <= size <= 7215 + 8 * 679 * 87
                    and (size - 7215) % 87 == 0,
                    "width",
                )
                raw = stream.read(size)
                demand(len(raw) == size, "missing data")
                trace.update(raw)
                count += 5 + (size - 7215) // 87
                x = np.frombuffer(payload[-680 * 40 : -680 * 8], "<f8").reshape(680, 4)
                k = np.asarray(list(map(int, next(votes(x, y, x[:0], lengths=(48,)))[0])))
                item = observe(raw, y, k)
                totals = list(map(sum, item["segments"]))
                if previous:
                    ref = previous[name]["paired"][person]
                    demand([ref[0], *ref[3:]] == totals, "historical scores")
                else:
                    demand(target["paired"][world][person] == totals[4] - totals[0], "stress midpoint")
                logs[name].append(item)
            for w, name in enumerate(WORLDS):
                demand(len(logs[name]) == 20, "persons")
                if target:
                    demand(
                        sum(sum(p["segments"][0]) for p in logs[name]) == target["controls"][w],
                        "stress reference",
                    )
                panels.append(dict(seed=seed, world=name, people=logs[name], summary=summary(logs[name])))
        demand(not stream.read(1) and trace.hexdigest() == meta["trace"], "trace")
    return dict(
        schema="tfcd.entry-swap.v1",
        protocol=PLAN,
        tape=meta,
        paths=count,
        order=["K48", *KEYS],
        edges=list(EDGES),
        fields=FIELDS,
        directions=[[KEYS[j], KEYS[k]] for j, k in PAIRS],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "har", "immediate", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har, args.immediate))
