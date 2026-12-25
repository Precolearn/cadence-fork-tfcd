"""Enumerate each anonymous receiver separately, then merge at most one faulty branch."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from check_deferred_check import verify_style
from check_paired_receipt import branches, split_rows
from check_qualified_check import offers
from check_query_cost import prepare
from check_validity import ROOT, require, sha

MODES = ("once", "adjacent", "owner", "pool")


def blocks(mode, run):
    require(mode in MODES, "style")
    positions = range(len(run))
    if mode == "once":
        return [[i] for i in positions]
    if mode == "pool":
        return [list(positions)]

    def person(i):
        return run[i][0][1]

    if mode == "adjacent":
        return [list(g) for _, g in groupby(positions, key=person)]
    grouped = defaultdict(list)
    for t in positions:
        grouped[person(t)].append(t)
    return list(grouped.values())


def project(mode, run):
    moments = [tick for (tick, _), _ in run]
    require(moments == sorted(set(moments)) and len(moments) > 0, "timeline")
    sets = []
    clean = [None] * len(run)
    for indexes in blocks(mode, run):
        local = [(moments[j], run[j][1]) for j in indexes]
        options = branches("replace-1", local)
        variants = []
        for act in options:
            steps = {}
            for current, (take, cost, prior, source) in zip(indexes, act, strict=True):
                j = indexes[source] if source is not None else None
                if prior:
                    require(j < current and moments[j] + 1 <= moments[current], "settlement")
                steps[current] = (take, cost, prior, j)
            variants.append(steps)
        for j, choice in variants[0].items():
            require(clean[j] is None, "duplicate")
            clean[j] = choice
        sets.extend(variants[1:])
    out = [tuple(clean)]
    for change in sets:
        out.append(tuple(change.get(t, v) for t, v in enumerate(clean)))
    require(len(out) == 1 + sum(r + s for _, r, s, _ in clean), "one error per history")
    return out


def tariff(k):
    # Minimize over all possible numbers of paid claims with and without singletons.
    if k == 0:
        return 0
    return min(
        2 * c if not single else c + 1
        for c in range(1, k + 1)
        for single in (0, 1)
        if 2 * (c - single) >= k and c > single
    )


def bounds(cases, target, limit):
    """At a fixed budget maximize the number of useful choices in the relaxation."""
    require(min(target, limit) >= 0 and all(min(a, b) >= 0 for a, b in cases), "domain")
    n = sum(a + b for a, b in cases)
    last = max(limit, 4 * n)
    values = np.zeros(last + 1, dtype=np.int32)
    for a, b in cases:
        best = values.copy()
        for gain in range(1, a + b + 1):
            pay = tariff(gain) + tariff(max(0, gain - b))
            if pay <= last:
                best[pay:] = np.maximum(best[pay:], values[:-pay] + gain)
        values = best
    require(values[-1] == n, "terminal")
    fee = int(np.searchsorted(values, target)) if n >= target else None
    return dict(limit=n, needed=fee, possible=int(values[limit]))


def verify_policy(mode, paths, goal, n, size, first, old):
    low = initial = fail = broken = used = other = 0

    def inspect(style, data):
        nonlocal low, initial, fail, broken, used, other
        routes = project(style, data)
        for i, decisions in enumerate(routes):
            by_id = Counter()
            took = []
            floor = 0
            for ((_, who), correct), (accept, ask, _, _) in zip(data, decisions, strict=True):
                if not accept:
                    continue
                by_id[who] += 2 * int(correct) - 1
                floor = min(floor, min(by_id.values()))
                if i == 0 and not ask:
                    used += 1
                    other += took[-1] != who
                took.append(who)
            if i == 0:
                initial = min(initial, floor)
                broken += floor < 0
            low = min(low, floor)
            fail += floor < 0
        return routes

    stats = verify_style(mode, paths, goal, n, size, first, old["original"], branch=inspect)
    if mode == "pool":
        ref = old["methods"]["replace-1"]
        require(all(ref[k] == stats[k] for k in stats), "shared reference")
    else:
        require(low == 0, "owner loss")
    return {
        **{k: v for k, v in stats.items() if k != "candidate"},
        "clean_floor": initial,
        "fault_floor": low,
        "harmed_clean_paths": broken,
        "harmed_branches": fail,
        "direct_uses": used,
        "cross": other,
        "passes": stats["meets"] and low == 0 and stats["risk"]["stream"]["gain"] >= goal,
    }


def group(rows, meta, old):
    size = meta["population"]
    codes = range(meta["draws"][0] - meta["origin"], meta["draws"][1] - meta["origin"] + 1)
    events = prepare(rows, draws=codes)
    goal = sum(e[5] for e in events if e[2] == 3)
    groups = defaultdict(list)
    before = defaultdict(dict)
    for row, event in zip(rows, events, strict=True):
        require(0 <= event[4] < size, "recipient index")
        key = row[1:6]
        tick = int.from_bytes(row[7:9], "big")
        groups[key].append((event[0], (tick, event[4]), *event[1:]))
    times = []
    capacities = {m: [] for m in ("pool", "owner", "once")}
    mirrored = repeated = selected = 0
    users = set()
    strata = set()
    for code, data in groups.items():
        side, index, model, _, world = code
        gen = np.random.default_rng([25122641, side, index + meta["origin"], model])
        gen.integers(160, 241)
        stop = int(gen.integers(420, 501))
        offered = list(offers(data, "started"))
        if world > 1:
            for e in data:
                t = e[1][0]
                if t < stop:
                    shared = (e[0], e[1], e[2], e[5], e[6], e in offered)
                    pair = before[code[:-1], t]
                    require(world not in pair, "duplication")
                    pair[world] = shared
        if not offered:
            continue
        selected += len(offered)
        repeated += len(offered) - len({v[1][1] for v in offered})
        times.append([e[1:] for e in offered])
        if world == 3:
            slots = defaultdict(lambda: [0, 0])
            for e in offered:
                users.add(e[5])
                strata.add(e[2])
                if e[6] > 0:
                    slots[e[5]][int(e[1][0] >= stop)] += 1
            if slots:
                early, late = map(sum, zip(*slots.values(), strict=True))
                capacities["pool"].append((early, late))
                capacities["owner"].extend(slots.values())
                capacities["once"].extend([(1, 0)] * early + [(0, 1)] * late)
    for pair in before.values():
        require(set(pair) == {2, 3} and pair[2] == pair[3], "early history")
        mirrored += 1
    require(users == set(range(size)) and strata == set(range(32)), "coverage")
    require(goal == old["required"] and len(rows) == old["events"], "count")
    limit = min(len(rows), old["first"] * 9 // 10)
    return dict(
        size=size,
        events=len(rows),
        required=goal,
        budget=limit,
        counts=dict(mirrored=mirrored, repeated=repeated, selected=selected),
        floors={k: bounds(v, goal, limit) for k, v in capacities.items()},
        methods={
            mode: verify_policy(mode, times, goal, len(rows), size, old["first"], old) for mode in MODES
        },
    )


def verify(folder, report):
    root = ROOT / "research"
    previous = root / "evidence/paired-receipt.json"
    main = root / "evidence/qualified-check.json"
    source = json.loads(main.read_bytes())["trace"]["trials"]
    ref = json.loads(previous.read_bytes())["panels"]
    result = json.loads(report.read_bytes())
    panels = {}
    for key, meta in source.items():
        with gzip.open(folder / (key + ".bin.gz"), "rb") as f:
            raw = f.read(meta["events"] * 19 + 1)
        require(
            len(raw) == meta["events"] * 19 and hashlib.sha256(raw).hexdigest() == meta["disputes"],
            "input",
        )
        panels[key] = {arm: group(rows, meta, ref[key][arm]) for arm, rows in split_rows(raw)}
        require(panels[key] == result["panels"][key], "trial " + key)
        print(key, flush=True)
    require(
        result
        == dict(
            schema="tfcd.owner-balance.v1",
            protocol=sha(root / "OWNER_BALANCE_PROTOCOL.md"),
            source=sha(main),
            parent=sha(previous),
            primary="owner",
            panels=panels,
        ),
        "whole study",
    )
    print("Verified owner prefixes, eligibility, one-fault merges and optimistic budgets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "report"):
        parser.add_argument(arg, type=Path)
    verify(**vars(parser.parse_args()))
