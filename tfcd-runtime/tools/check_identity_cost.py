"""Check the pairwise bill by exact integer dynamic programming without the sorted allocation rule."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_query_cost import prepare
from check_recipient import reconstruct
from check_settled_credit import archives, include
from check_validity import ROOT, require, sha

PLAN = "e024394031250426a1cf506935429434ba27aef41107ea545b2fe58940df4034"
PREVIOUS = "52c082af2472d8c29436a5f18f33f6eb5af268283a2f4c59e50cd5ca2efcfd69"


def curve(capacities, *, share=True):
    """Minimum relaxed fee at each exact win count, combining one pair of worlds at a time."""
    size = sum(sum(item) for item in capacities)
    penalty = 8 * size + 1
    cost = np.full(size + 1, penalty, dtype=np.int64)
    cost[0] = 0
    reached = 0
    for before, after in capacities:
        require(before >= 0 and after >= 0, "opportunities")
        prior = cost[: reached + 1].copy()
        for count in range(1, before + after + 1):
            fee = 2 * count + 1
            if share and count > after:
                fee += 2 * (count - after) + 1
            section = cost[count : count + reached + 1]
            np.minimum(section, prior + fee, out=section)
        reached += before + after
    require(
        reached == size and np.all(cost < penalty) and np.all(np.diff(cost) > 0), "finite monotone curve"
    )
    return cost.tolist()


def bound(capacities, target, budget):
    combined = curve(capacities)
    alone = curve(capacities, share=False)
    a = sum(x for x, _ in capacities)
    b = sum(x for _, x in capacities)
    largest = max(i for i, price in enumerate(combined) if price <= budget)
    return dict(
        early=a,
        late=b,
        forced=max(0, target - b),
        solo=alone[target] if target < len(alone) else None,
        lower=combined[target] if target < len(combined) else None,
        maximum=largest,
        fee=combined[largest],
        next_fee=combined[largest + 1] if largest + 1 < len(combined) else None,
        excluded=largest < target,
    )


def check_block(records, first, shift):
    checked = prepare(records, draws=range(first - shift, first + 24 - shift))
    shared = defaultdict(dict)
    paired = 0
    matches = hashlib.sha256()
    points = [defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])]
    target = 0
    keys = {}
    for line, event in zip(records, checked, strict=True):
        if event[2] < 2:
            continue
        side, short, model, initial, kind = line[1:6]
        clocks = side, short + shift, model
        if clocks not in keys:
            keys[clocks] = 420 + int(
                np.random.default_rng([25122641, *clocks]).integers(0, 81, size=2)[1]
            )
        after = int.from_bytes(line[7:9], "big") >= keys[clocks]
        path = (*clocks, initial)
        if not after:
            entry = line[1:5] + line[6:]
            where = line[7:9]
            if kind == 2:
                require(where not in shared[path], "duplicate tick")
                shared[path][where] = entry
            else:
                require(shared[path].pop(where, None) == entry, "unequal pair")
                matches.update(entry)
                paired += 1
        if kind != 3:
            continue
        target += event[5]
        if event[5] > 0:
            points[0][path][int(after)] += 1
            if include(event[0]):
                points[1][path][int(after)] += 1
    require(not any(shared.values()), "missing return")
    costs = [bound(list(group.values()), max(0, target), len(records)) for group in points]
    return dict(
        draws=[first, first + 23],
        events=len(records),
        required=target,
        paired=paired,
        matched=matches.hexdigest(),
        all=costs[0],
        admitted=costs[1],
    )


def read_file(path, info):
    with gzip.open(path) as f:
        data = f.read(19 * info["events"] + 1)
    require(
        len(data) == 19 * info["events"] and hashlib.sha256(data).hexdigest() == info["disputes"],
        "archived votes",
    )
    return data


def groups(blob, allowed, shift):
    results = defaultdict(list)
    for i in range(0, len(blob), 19):
        line = blob[i : i + 19]
        require(len(line) == 19 and line[0] < 2, "record")
        batch = (line[2] + shift - 9) // 24
        require(batch in allowed, "unregistered draw")
        results[line[0], batch].append(line)
    require(len(results) == 2 * len(allowed), "missing arm")
    return results


def verify(previous, wear, har, folder):
    old, source = archives(*previous[:6], har)
    parent = ROOT / "research/evidence/borrow-credit.json"
    history = ROOT / "research/evidence/settled-credit.json"
    device = ROOT / "research/evidence/wear-transfer.json"
    require(
        sha(ROOT / "research/IDENTITY_COST_PROTOCOL.md") == PLAN and sha(parent) == PREVIOUS,
        "precommitment",
    )
    data = json.loads(parent.read_bytes())
    require(sha(history) == data["prior"], "prior")
    old.append(read_file(previous[6], json.loads(history.read_bytes())["trace"]))
    old.append(read_file(previous[7], data["trace"]))
    with TemporaryDirectory() as scratch:
        tape, wire = reconstruct(Path(scratch), har, range(297, 345), origin=288)
    stamp = dict(protocol=PLAN, prior=PREVIOUS, har=source, draws=[[297, 320], [321, 344]], origin=288)
    meta = dict(
        events=len(tape) // 19,
        disputes=hashlib.sha256(tape).hexdigest(),
        selection=stamp,
        wire=wire,
        streams=30720,
        ticks=20889600,
    )
    require(
        read_file(folder / "opportunities.bin.gz", meta) == tape
        and json.loads((folder / "selection.json").read_bytes()) == stamp
        and json.loads((folder / "trace.json").read_bytes()) == meta,
        "holdout",
    )
    layouts = {"native": [], "dual64": []}
    for j, (part, allowed) in enumerate(
        zip(
            [*old, tape],
            [(0, 1), (2,), (3,), (4,), (5,), (6, 7), (8, 9), (10, 11), (12, 13)],
            strict=True,
        )
    ):
        shift = 0 if j < 7 else (240 if j == 7 else 288)
        pool = groups(part, allowed, shift)
        for arm, name in enumerate(layouts):
            for block in allowed:
                report = check_block(pool[arm, block], 9 + 24 * block, shift)
                layouts[name].append(report)
                print("Verified", name, block, flush=True)
    devices = {}
    observations = json.loads(device.read_bytes())
    for name in ("phone", "watch"):
        raw = read_file(wear / (name + ".bin.gz"), observations["trace"]["devices"][name])
        pool = groups(raw, (0,), 0)
        devices[name] = {k: check_block(pool[i, 0], 9, 0) for i, k in enumerate(layouts)}
    no = any(w["all"]["maximum"] < w["required"] for w in layouts["dual64"][-2:])
    expected = dict(
        schema="tfcd.identity-cost.v1",
        protocol=PLAN,
        trace=meta,
        prior=PREVIOUS,
        wear=sha(device),
        layouts=layouts,
        devices=devices,
        excluded_in_holdout=no,
    )
    require(json.loads((folder / "identity-cost.json").read_bytes()) == expected, "assignment")
    print("Verified matching histories, capacity constraints, cost minima and affordable ceilings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, nargs=8)
    parser.add_argument("wear", type=Path)
    parser.add_argument("har", type=Path)
    parser.add_argument("folder", type=Path)
    verify(**vars(parser.parse_args()))
