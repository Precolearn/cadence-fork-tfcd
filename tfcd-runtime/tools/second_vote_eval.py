"""Cost of a second vote under one raw fault. The comparison never trains a new policy."""

import argparse
import gzip
import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from applicability_models import Neighbors
from fault_eval import demand, save
from single_fault_eval import CASES, ROOT
from single_fault_scores import read_family, recoveries

from tfcd.artifacts import digest, fixture

RULE = "81e3a40b797e8b41a7dd6bb167f096a1b5ea756fae170caa05462a6d255aa3f4"
LEDGER = "d688fc6c2a90a048ea3d40ef51ee2cfbeb6aa1d06ffe4d3e60115d5cfbbae9e4"
PROTOCOL = ROOT / "research/SECOND_VOTE_PROTOCOL.md"
ALL = set(range(32))
FIXED = {
    "single": set(),
    "repeat": ALL,
    "failure": {k for k in ALL if k % 2 == 0},
    "success": {k for k in ALL if k % 2},
    "conflict": {k for k in ALL if k % 2 == k // 16},
}
FIELDS = ("clean", "late", "hold", "either")


def resolve(truth, errors, check):
    answers = [truth ^ f for f in errors]
    if not check:
        return answers[0], 1
    if answers[0] == answers[1]:
        return answers[0], 2
    return answers[2], 3


def votes():
    count = 0
    for truth, guard in product((0, 1), repeat=2):
        for err in product((0, 1), repeat=3):
            if sum(err) > 1:
                continue
            y, n = resolve(truth, err, guard)
            demand(y == truth ^ (err[0] and not guard), "raw error")
            demand(n == 1 + guard + guard * int(err[0] != err[1]), "budget")
            count += 1
    return count


def keys(x, y, actions, asked, lag):
    prev = 7
    local = Neighbors(48)
    disagree = {}
    out = []
    for t, point in enumerate(x):
        if asked[t]:
            disagree[t] = int(local.predict(point) != actions[t])
        j = t - lag
        if j >= 0 and asked[j]:
            ok = int(actions[j] == y[j])
            out.append(16 * disagree[j] + 2 * prev + ok)
            prev = (prev * 2 + ok) % 8
            local.learn(x[j], int(actions[j]), bool(ok))
    return np.array(out, dtype="u1")


def record(batch, x, y, hold, lag):
    a, q, z = batch.transpose(1, 0, 2)
    codes = keys(x, y, a[0], q[0], lag)
    t = recoveries(a == y)
    demand(((t[0] > 0) & (t[0] <= 42)).all(), "uncertified baseline")
    late = np.any((t[1:] == 0) | (t[1:] > 42), axis=1)
    correct = np.sum(z == hold, axis=1)
    lower = correct[1:] < correct[0]
    union = late | lower
    n = len(codes)
    demand(len(union) == int(q[0].sum()) and not np.any(union[n:]), "unsettled influence")
    clean = np.bincount(codes, minlength=32)
    flags = [np.bincount(codes[f[:n]] ^ 1, minlength=32) for f in (late, lower, union)]
    trace = bytes(codes) + bytes(late.astype("u1")) + bytes(lower.astype("u1"))
    return (np.stack([clean, *flags]), len(union), int(q.sum(axis=1).max()), trace)


def fit(hist, size):
    demand(size in (2, 16, 32), "table")
    keys = {k % size for k in ALL if hist[3, k]}
    return {k for k in ALL if k % size in keys}


def cost(table, hist):
    cover = np.array([k in table for k in range(32)])
    return dict(
        extra=int(hist[0, cover].sum()),
        late=int(hist[1, ~cover].sum()),
        hold=int(hist[2, ~cover].sum()),
        either=int(hist[3, ~cover].sum()),
    )


def evaluate(ledger, path):
    demand(digest(PROTOCOL) == RULE, "protocol")
    _, x, y = fixture()
    target = np.argmax(x[:, :, :2], axis=2)
    h = hashlib.sha256()
    outputs = {}
    with gzip.open(ledger, "rb") as f:
        for clock, name, reps in CASES:
            hashes = [hashlib.sha256(), hashlib.sha256()]
            hist = np.zeros((2, 4, 32), dtype=int)
            totals = [Counter(), Counter()]
            for _ in range(reps):
                for i in range(20):
                    b = i % 2
                    hist_i, q, peak, trace = record(
                        read_family(f, h),
                        x[i],
                        y[i],
                        target[(i + 10) % 20],
                        4 if clock == "delayed" else 0,
                    )
                    hist[b] += hist_i
                    totals[b].update(streams=1, paid=q, pending=q - int(hist_i[0].sum()))
                    totals[b]["max_votes"] = max(totals[b]["max_votes"], 2 * peak + 1)
                    hashes[b].update(trace)
            results = {}
            for b, label in enumerate(("even", "odd")):
                r = hist[b]
                strategies = {k: cost(v, r) for k, v in FIXED.items()}
                layouts = {}
                for size in (2, 16, 32):
                    joint = fit(hist.sum(axis=0), size)
                    table = fit(hist[1 - b], size)
                    layouts[str(size)] = sorted({k % size for k in table})
                    strategies[f"all{size}"] = cost(joint, r)
                    strategies[f"swap{size}"] = cost(table, r)
                    demand(strategies[f"all{size}"]["either"] == 0, "missing class")
                results[label] = dict(
                    counts=totals[b],
                    observations=dict(zip(FIELDS, r.tolist(), strict=True)),
                    layouts=layouts,
                    policies=strategies,
                    trace=hashes[b].hexdigest(),
                )
            passed = all(
                z["policies"]["swap32"]["either"] == 0
                and z["policies"]["swap32"]["extra"] < z["policies"]["repeat"]["extra"]
                for z in results.values()
            )
            outputs[clock + "/" + name] = dict(receivers=results, passed=passed)
            print(clock, name, passed, flush=True)
        demand(not f.read(1) and h.hexdigest() == LEDGER and digest(PROTOCOL) == RULE, "source")
    save(path, dict(protocol=RULE, source=LEDGER, patterns=votes(), groups=outputs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    evaluate(args.ledger, args.output)
