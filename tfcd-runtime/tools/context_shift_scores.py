"""Measure fixed-history evidence for a sign change separately from the action comparison."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from context_shift_eval import ARMS, PLAN, PRIOR, STEPS, WIDTH, R, inputs
from fault_eval import demand

from tfcd.artifacts import digest, write

ALERTS = ("sign", "raw", "rank")
CHOICES = ("recent", "raw", "history")
CASES = ("fixed", "fault", "change")


def leaders(errors, correct):
    """Each row is one returned label, each column one candidate."""
    demand(errors.ndim == 2 and errors.shape[1] and np.all((errors == 0) | (errors == 1)), "loss matrix")
    values = errors.sum(axis=0, dtype=int)
    scores = values[None, :]
    if correct and len(errors):
        scores = np.vstack([scores, values + 1 - 2 * errors.astype(int)])
    return (scores == scores.min(1, keepdims=True)).any(0)


def alarm(losses, method):
    demand(method in ALERTS and len(losses) > 40, "alarm type")
    robust = method != "raw"
    old = leaders(losses[:20], robust)
    if method != "rank" and np.any(losses[:20, old].sum(0) > 9 - int(robust)):
        return -1
    for t in range(40, len(losses)):
        now = losses[t - 20 : t]
        if method == "rank":
            if not np.any(old & leaders(now, True)):
                return t
        elif np.all(now[:, old].sum(0) >= 11 + int(robust)):
            return t
    return 0


def choose(options, shown, method):
    demand(method in CHOICES and len(shown) == len(options), "choice type")
    mismatches = options != shown[:, None]
    chosen = []
    for t, pred in enumerate(options):
        left = 0 if method == "history" else max(0, t - 20)
        active = leaders(mismatches[left:t], method != "raw")
        chosen.append(pred[active][0] if len(set(pred[active])) == 1 else pred[-1])
    return np.array(chosen)


def action_score(chosen, live, truth, k):
    h, a = live.T
    before = h == truth
    after = chosen == truth
    hit = a == truth
    span = slice(k + 1, k + 21)
    return list(
        map(
            int,
            [
                before.sum(),
                hit.sum(),
                after.sum(),
                (after & ~before).sum(),
                (before & ~after).sum(),
                int(after.sum() < before.sum()),
                before[span].sum(),
                hit[span].sum(),
                after[span].sum(),
            ],
        )
    )


def one(bank, path, y, k, world, case):
    truth = y ^ world
    shown = truth.copy()
    if case == "change":
        truth[k:] ^= 1
        shown = truth.copy()
    if case == "fault":
        shown[k] ^= 1
    loss = bank != shown[:, None]
    alert = {name: alarm(loss, name) for name in ALERTS}
    proposal = np.column_stack([bank, path[:, 0]])
    scores = {name: action_score(choose(proposal, shown, name), path, truth, k) for name in CHOICES}
    return alert, scores


def combine(items):
    size = len(items)
    alerts = {}
    scores = {}
    for method in ALERTS:
        points = {}
        for kind in CASES:
            ticks = np.array([case[kind][0][method] for _, case in items])
            cuts = np.array([k for k, _ in items])
            delays = ticks - cuts
            timely = (delays > 0) & (delays <= 42)
            points[kind] = dict(
                unsupported=int((ticks < 0).sum()),
                absent=int((ticks == 0).sum()),
                early=int(((ticks > 0) & (delays <= 0)).sum()),
                fired=int((ticks > 0).sum()),
                within=int(timely.sum()),
                late=int((delays > 42).sum()),
                first=ticks.tolist(),
            )
        passed = (
            all(points[name]["fired"] * 20 <= size for name in CASES[:2])
            and points["change"]["within"] * 20 >= 19 * size
        )
        alerts[method] = dict(cases=points, passed=passed)
    for method in CHOICES:
        outcome = {}
        for kind in CASES:
            rows = np.array([case[kind][1][method] for _, case in items])
            total = rows.sum(0).tolist()
            differences = (rows[:, 2] - rows[:, 0]).tolist()
            outcome[kind] = dict(total=total, delta=differences)
        shift = outcome["change"]["total"]
        ok = all(d["total"][5] == 0 and d["total"][2] >= d["total"][1] for d in outcome.values())
        scores[method] = dict(cases=outcome, passed=ok and shift[8] > shift[6])
    return dict(cuts=[k for k, _ in items], alerts=alerts, scores=scores)


def evaluate(raw, y):
    record = np.frombuffer(raw, dtype="u1")
    g, seed, k = map(int, record[:3])
    bank = record[3:963].reshape(STEPS, 8)
    good = int((bank[0] != 255).sum())
    demand(0 < good <= 8 and np.all(bank[:, :good] < 2) and np.all(bank[:, good:] == 255), "contexts")
    banks = bank[:, :good]
    paths = record[963:].reshape(2, 3, STEPS, 2)
    demand(np.all(paths < 2) and 40 <= k < 78, "paths")
    output = {}
    for world, name in enumerate(("A", "B")):
        routes = paths[world]
        demand(
            np.array_equal(routes[0, : k + 1], routes[1, : k + 1])
            and np.array_equal(routes[1, : k + 2], routes[2, : k + 2]),
            "leaked future",
        )
        output[name] = (
            k,
            {kind: one(banks, routes[j], y, k, world, kind) for j, kind in enumerate(CASES)},
        )
    return (g, seed, k), output


def score(har, folder):
    parent = R / "evidence/context-set.json"
    demand(digest(parent) == PRIOR and digest(R / "CONTEXT_SHIFT_PROTOCOL.md") == PLAN, "protocol")
    traces = json.loads((folder / "trace.json").read_bytes())
    demand(traces["har"] == digest(har) == json.loads(parent.read_bytes())["trace"]["har"], "source")
    signed = hashlib.sha256()
    test = [(coord, y) for coord, _, _, _, _, y in inputs(har)]
    layouts = {}
    alarm_pass = action_pass = True
    with gzip.open(folder / "revisit.bin.gz") as source:
        for arm in ARMS:
            groups = {name: {"A": [], "B": []} for name in ("founder", "known", "fresh")}
            for coord, y in test:
                raw = source.read(WIDTH)
                demand(len(raw) == WIDTH, "short branch")
                signed.update(raw)
                here, results = evaluate(raw, y)
                demand(here == coord, "order")
                group = ("founder", "known", "fresh")[min(coord[0], 2)]
                for key, v in results.items():
                    groups[group][key].append(v)
            layout = {
                group: {w: combine(items) for w, items in both.items()} for group, both in groups.items()
            }
            for result in layout["fresh"].values():
                alarm_pass &= result["alerts"]["sign"]["passed"]
                action_pass &= result["scores"]["recent"]["passed"]
            layouts[arm] = layout
            print(arm, flush=True)
        demand(not source.read(1) and signed.hexdigest() == traces["records"], "record digest")
    return dict(
        schema="tfcd.context-shift.v1",
        protocol=PLAN,
        prior=PRIOR,
        trace=traces,
        layouts=layouts,
        alert_passed=alarm_pass,
        action_passed=action_pass,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write(args.folder / "context-shift.json", score(args.har, args.folder))
