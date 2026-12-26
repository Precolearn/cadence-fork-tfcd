"""Separate test membership and order effects on frozen personal decisions."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, matrices, source
from first_risk_scores import act
from frozen_forecasts import FAMILIES, FIRST, ROOT, faults, inputs, propose

from tfcd.artifacts import digest

PLAN = "0372463f979824b0fcd7521901e2eced4fac9e7e6f491c0b53e0794d409ba9e0"
PARENT = "8d3b27f7d6f2b081018f003d76f0ed8ab76e03d2352ff02c47763bcfe827d1d0"
FIELDS = [
    "n",
    "home",
    "default",
    "knn",
    "rolling",
    "net",
    "waiting",
    "stopped",
    "empty",
    "failed",
    "first_win",
    "won",
    "lost",
    "attempted",
    "frozen",
    "frozen_net",
    "frozen_wait",
    "frozen_stop",
    "frozen_empty",
    "frozen_failed",
]
OLD = ["n", "home", "knn", "raw", "net", "excluded", "retained", "retained_n", "failed"]
FACTORS = ("warm_set", "warm_order", "class_order", "within")
WEIGHTS = (8, 4, 2, 1)


def orderings(draw, file, y):
    warm = (draw[:FIRST], file[:FIRST])
    seen = set(warm[0] + warm[1])
    tail = [[v for v in seq if v not in seen] for seq in (draw, file)]
    for k in range(16):
        w = set(warm[k >> 3])
        a = [v for v in (file if k & 4 else draw) if v in w]
        pools = tail[k & 1]
        lookup = [[v for v in pools if y[v] == label] for label in (0, 1)]
        use = list(map(iter, lookup))
        b = [next(use[y[v]]) for v in tail[(k >> 1) & 1]]
        demand(len(a) == FIRST and len(set(b)) == len(b) and set(b) == set(tail[0]), "membership")
        yield a + b


def decompose(points):
    total = [0] * 4
    for order in permutations(range(4)):
        at = 0
        for j in order:
            step = at | WEIGHTS[j]
            total[j] += int(points[step] - points[at])
            at = step
    demand(sum(total) == 24 * (points[15] - points[0]), "Shapley sum")
    span = []
    for w in WEIGHTS:
        change = [int(points[k + w] - points[k]) for k in range(16) if not k & w]
        span.extend([min(change), max(change)])
    return total + span


def process(y, h, c):
    chosen = act(h, c, y.__getitem__, "first")
    first = None
    win = loss = total = net = waiting = stopped = empty = minimum = 0
    ledger = []
    for t, truth in enumerate(y):
        gain = 0
        if c[t] != h[t]:
            point = 1 if c[t] == truth else -1
            total += point
            if first is None:
                first = t
            if chosen[t] != h[t]:
                gain = point
                if t != first:
                    win += point > 0
                    loss += point < 0
            elif t < first + 5:
                waiting += point
            elif c[first] != y[first]:
                stopped += point
            else:
                empty += point
        net += gain
        minimum = min(minimum, net)
        ledger.append(gain)
    attempted = int(first is not None)
    failed = int(first is not None and y[first] != c[first])
    demand(
        net == total - waiting - stopped - empty and net == attempted - 2 * failed + win - loss, "returns"
    )
    demand(minimum == -failed and (not failed or net == -1), "first failure")
    return (
        [total, net, waiting, stopped, empty, failed, attempted - failed, win, loss, attempted],
        ledger,
        chosen,
    )


def assess(seq, truth, choices):
    def take(x):
        return [x[i] for i in seq]

    y = take(truth)
    opts = [take(v) for v in choices[:-2]]
    h = opts[1][FIRST:]
    d = opts[0][FIRST:]
    knn = take(choices[-2])[FIRST:]
    missed = faults(y, opts)
    fixed = opts[propose(missed[FIRST - 4])][FIRST:]
    dynamic = [opts[propose(missed[t - 4])][t] for t in range(FIRST, len(y))]
    target = y[FIRST:]
    main, gains, chosen = process(target, h, dynamic)
    other, _, freeze = process(target, h, fixed)
    scores = [sum(v == k for v, k in zip(a, target, strict=True)) for a in (h, d, knn)]
    record = bytes([*target, *dynamic, *chosen, *fixed, *freeze])
    return [len(target), *scores, *main, *other[:6]], gains, record


def summary(draw, file, y, options, mark):
    common = list(orderings(draw, file, y))
    keep = set(common[0][FIRST:])
    old = []
    paired = []
    for n, seq in enumerate([draw, file, *common]):
        result, gains, record = assess(seq, y, options)
        mark.update(len(seq).to_bytes(2, "little"))
        mark.update(np.asarray(seq, dtype="<u2").tobytes())
        mark.update(record)
        if n < 2:
            matched = sum(z for i, z in zip(seq[FIRST:], gains, strict=True) if i in keep)
            old.append(
                [
                    result[0],
                    result[1],
                    result[3],
                    result[4],
                    result[5],
                    result[5] - matched,
                    matched,
                    len(keep),
                    result[9],
                ]
            )
        else:
            paired.append(result)
    demand(len({tuple(p[:4]) for p in paired}) == 1, "constant questions")
    for j in range(0, 16, 4):
        demand(len({p[14] for p in paired[j : j + 4]}) == 1, "fixed candidate on same set")
    return np.asarray(old), np.asarray(paired)


def shape(old, table):
    old_diff = int(old[1, 4] - old[0, 4])
    removed = int(old[1, 5] - old[0, 5])
    compressed = int(table[-1, 5] - table[0, 5])
    residual = int(old[1, 6] - old[0, 6]) - compressed
    demand(removed + residual + compressed == old_diff, "bridge")
    shares = [decompose(table[:, j]) for j in (5, 4, 9, 15)]
    return dict(
        before=old.tolist(),
        paired=table.tolist(),
        bridge=[old_diff, removed, residual, compressed],
        shares=shares,
    )


def separate(raw, parts):
    keep = []
    used = set()
    for j in raw:
        if used.isdisjoint(parts[j]):
            keep.append(j)
            used.update(parts[j])
    demand(len(used) == 2 * len(keep) and len(keep) >= 32, "halves")
    return keep


def empty():
    return np.zeros((2, len(OLD)), dtype=int), np.zeros((16, len(FIELDS)), dtype=int)


def score(har, folder):
    doc = ROOT / "research"
    prior = doc / "evidence/first-risk.json"
    demand(digest(doc / "MATCHED_ORDER_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "source")
    previous = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    ids, y, parts = source(har)
    cases = {}
    persons = defaultdict(empty)
    total = defaultdict(empty)
    for label, rows in groups.items():
        first = DRAWS_ALL[label.split("/")[0]]
        groupsums = defaultdict(empty)
        stamp = hashlib.sha256()
        for i, row in enumerate(rows):
            rng = np.random.default_rng([i + 200 + first, hard.SEEDS["real_te"]])
            sample = hard.draw_balanced(parts, y, rng)[2]
            owners = ids[sample]
            target = y[sample].tolist()
            demand(
                owners.tolist() == row["person"] and target == list(map(int, row["truth"])), "identity"
            )
            both = {m: matrices(row, m).tolist() for m in FAMILIES}
            for person in sorted(set(row["person"])):
                draw = np.flatnonzero(owners == person).tolist()
                file = sorted(draw, key=sample.__getitem__)
                for group, ordered in (("all", file), ("unique", separate(file, parts[sample]))):
                    for name, answers in both.items():
                        key = name + "/" + group
                        stamp.update(bytes([i, person]))
                        old, panel = summary(sorted(ordered), ordered, target, answers, stamp)
                        for acc, table in (groupsums[key], persons[key, person], total[key]):
                            acc += old
                            table += panel
        out = {key: shape(*value) for key, value in groupsums.items()}
        for name in FAMILIES:
            for j, tag in enumerate(("full/draw", "full/file")):
                baseline = previous["cells"][label][name][tag]
                prefix = out[name + "/all"]["before"][j]
                demand(
                    prefix[:3] == [baseline["ref"][i] for i in (0, 1, 3)]
                    and prefix[1] + prefix[4] == baseline["policies"]["rolling-first"][0]
                    and prefix[8] == baseline["policies"]["rolling-first"][5],
                    "previous",
                )
        cases[label] = dict(trace=stamp.hexdigest(), groups=out)
        print(label, out["native/all"]["bridge"], flush=True)
    return dict(
        schema="tfcd.matched-order.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        ledger=previous["ledger"],
        fields=FIELDS,
        old=OLD,
        factors=list(FACTORS),
        metrics=["net", "rolling", "failed", "frozen_net"],
        cells=cases,
        totals={key: shape(*value) for key, value in total.items()},
        people={key + "/" + str(who): shape(*value) for (key, who), value in persons.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    save(args.output, score(args.har, args.folder))
