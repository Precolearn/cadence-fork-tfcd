"""Compare the same early memory across disjoint source and recipient groups."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from anchor_return_scores import monitor
from capacity_build import compile_variant
from context_lock_eval import run_knn, run_native
from fault_eval import demand, save
from file_order_scores import source
from learning_eval import SWITCHES
from live_context_eval import ROOT, train_data
from live_context_scores import account

from tfcd.artifacts import digest, fixture

PLAN = "da1ac619705377df7399461a0c8305426ecde2610d18a293a9a8f206f3133d32"
PARENT = "8c90d7a98900040b927faa17ec7704fa0308deb45f522b39c2981211ceb8e449"
GROUPS = ("train", "test")
WORLDS = ("fixed", "all", "one", "minor")
SEEDS = (2026122601, 2026122701, 2026122801)
RULES = ("shared", "own", "shared_hot", "own_hot", "still", "open", "pool", "slow")
METRICS = (
    "armed",
    "calibration",
    "flips",
    "alarm_runs",
    "exact",
    "timely",
    "longest",
    "net",
    "tried",
    "changed",
    "unchanged",
    "down",
    "worst",
    "wrong_scope",
    "corrected",
    "damaged",
)
PEAK = {"longest", "worst"}


def population(har):
    data, train = train_data(har)
    test, y, _ = source(har)
    demand(np.array_equal(y, data[3]) and not set(train) & set(test), "disjoint")
    return [(data[0], data[1], train), (data[2], data[3], test)]


def draw(groups, seed):
    rng = np.random.default_rng([seed, 97])
    changes = (np.array(SWITCHES) + rng.integers(-20, 21, 4)).tolist()
    picked = []
    for ind, (x, y, people) in enumerate(groups):
        ids = rng.permutation(sorted(set(people))).tolist()
        q, bits, index = hard.draw_balanced(x, y, np.random.default_rng([seed, 55 + ind]))
        picked.append((q, bits, people[index].tolist(), ids))
    return picked, changes


def variants(points, y, target):
    train = points[:24]
    labels = y[:24]
    new = target[24:]
    line = hard.ridge_pred(hard.ridge_fit(train, labels), new)

    def unit(z):
        return z / np.linalg.norm(z, axis=1)[:, None]

    dot = unit(new) @ unit(train).T
    ids = np.argsort(-dot, axis=1, kind="stable")[:, :3]
    scores = np.maximum(0, np.take_along_axis(dot, ids, axis=1) - 0.7) / 0.3
    hot = np.sum(scores * (2 * labels[ids] - 1), axis=1) > 0
    return line.tolist(), hot.astype(int).tolist()


def switch(owners, order, cuts, y, world):
    size = {"fixed": 0, "all": len(order), "one": 1, "minor": len(order) // 2}[world]
    selected = set(order[:size])
    mask = [p in selected for p in owners]
    regime = np.zeros(len(y), int)
    for t in cuts:
        regime[t:] ^= 1
    return (y ^ (regime & mask)).tolist(), mask, regime.tolist()


def choose(h, y, owners, guess, variant):
    enabled, correct, ticks, orientation = monitor(guess, y[24:], 14 if variant == "slow" else 8)
    if variant == "still":
        ticks = []
        orientation = [0] * len(orientation)
    shifted = [a ^ u for a, u in zip(guess[36:], orientation, strict=True)]
    proposals = shifted if enabled else h
    gains = [int(a == b) - int(v == b) for a, v, b in zip(proposals, h, y[60:], strict=True)]
    keys = owners if variant != "pool" else [0] * len(owners)
    used = account(gains, keys, 1, "open" if variant == "open" else "one")
    return enabled, correct, ticks, orientation, used


def grade(state, owners, affected, regime, cuts, global_change, protected):
    enabled, correct, events, orientation, taken = state
    # Grade scope errors only while the alarm asserts that *everybody*
    # needs the inverted direction.
    wrong = sum(
        bool(s) and not (changed and bit)
        for s, changed, bit in zip(orientation, affected, regime, strict=True)
    )
    good = []
    if global_change:
        for i, c in enumerate(cuts):
            delay = [t - c for t in events if c < t <= c + 42 and orientation[t - 60] == 1 - i % 2]
            if delay:
                good.append(delay[0])
    required = 4 if global_change else 0
    ok = enabled and len(events) == required == len(good)
    net = Counter()
    depth = Counter()
    for p, x in zip(owners, taken, strict=True):
        net[p] += x
        depth[p] = min(net[p], depth[p])
    worst = -min(depth.values())
    demand(not protected or worst <= 1, "account separation")
    changed = sum(v for v, b in zip(taken, affected, strict=True) if b)
    return [
        int(enabled),
        correct,
        len(events),
        int(bool(events)),
        int(ok),
        len(good),
        max(good, default=0),
        sum(taken),
        taken.count(1) + taken.count(-1),
        changed,
        sum(taken) - changed,
        sum(d < 0 for d in depth.values()),
        worst,
        wrong,
        taken.count(1),
        taken.count(-1),
    ]


def one(lib, model, inputs, tag, cuts, world, mark):
    x, base, owners, ordering = inputs[tag]
    y, mask, regime = switch(owners, ordering, cuts, base, world)
    old = run_native(model, lib, x, y, ())
    local = list(map(int, old["local"]))
    knn = run_knn(x, y, (), 48)["action"]

    def right(bits):
        return sum(int(v) == a for v, a in zip(bits[60:], y[60:], strict=True))

    counts = [right(old["action"]), right(old["local"]), right(knn)]
    for value in (owners, mask, y, old["action"], old["local"], knn):
        mark.update(bytes(map(int, value)))
    shared, sh = variants(*inputs[1 - tag][:2], x)
    own, here = variants(x, base, x)
    demand(local[24] == here[0], "stream origin")
    candidates = {"own": own, "shared_hot": sh, "own_hot": here}
    for table in (shared, own, sh, here):
        mark.update(bytes(table))
    choices = []
    for variant in RULES:
        result = choose(local[60:], y, owners[60:], candidates.get(variant, shared), variant)
        mark.update(bytes(result[3]))
        mark.update(bytes(v + 1 for v in result[4]))
        # Actual issued success is sufficient to recover the shadow truth.
        for h, default, truth, v in zip(local[60:], old["action"][60:], y[60:], result[4], strict=True):
            issued = h ^ int(v != 0)
            paid = issued == truth
            demand((paid == (issued == int(default))) == (truth == int(default)), "reference receipt")
        if variant == "shared":
            triggers = result[2]
        choices.append(
            grade(
                result,
                owners[60:],
                mask[60:],
                regime[60:],
                cuts,
                world == "all",
                variant not in ("pool", "open"),
            )
        )
    return counts, choices, [cuts, triggers, counts, choices[0]]


def combine(entries):
    d, h, k = map(sum, zip(*(row[0] for row in entries), strict=True))
    methods = {}
    for name, rows in zip(RULES, zip(*(v[1] for v in entries), strict=True), strict=True):
        methods[name] = {
            fn: (max if fn in PEAK else sum)(vs)
            for fn, vs in zip(METRICS, zip(*rows, strict=True), strict=True)
        }
    z = methods["shared"]
    wins = z["net"] >= max(0, k - h)
    return dict(
        default=d,
        home=h,
        knn=k,
        methods=methods,
        scores_ok=wins,
        passed=wins and z["worst"] <= 1 and z["exact"] == len(entries),
        pairs=[v[2] for v in entries],
    )


def score(har):
    demand(
        digest(ROOT / "research/COHORT_ALARM_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/anchor-return.json") == PARENT,
        "frozen",
    )
    original = json.loads((ROOT / "research/evidence/live-context.json").read_bytes())
    demand(digest(har) == original["trace"]["har"], "input")
    groups = population(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as out:
        lib = compile_variant(Path(out), "native")
        for start in SEEDS:
            streams = [draw(groups, start + i) for i in range(20)]
            for tag, key in enumerate(GROUPS):
                for world in WORLDS:
                    label = f"{start}/{key}/{world}"
                    mark = hashlib.sha256()
                    entries = [
                        one(lib, m, pair, tag, cuts, world, mark)
                        for m, (pair, cuts) in zip(models, streams, strict=True)
                    ]
                    cell = combine(entries)
                    cell["trace"] = mark.hexdigest()
                    cells[label] = cell
                    print(
                        label,
                        cell["methods"]["shared"]["exact"],
                        cell["methods"]["shared"]["net"],
                        flush=True,
                    )
    return dict(
        schema="tfcd.cohort-alarm.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(METRICS),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.har))
