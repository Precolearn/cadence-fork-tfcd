"""Compare clocked and alarmed retention of past evidence. Offline controls only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from anchor_return_scores import monitor
from check_context_lock import votes
from cohort_alarm_scores import GROUPS, SEEDS, WORLDS, draw, population, switch, variants
from fault_eval import demand, save
from live_context_eval import ROOT
from live_context_scores import account
from route_balance_scores import FIELDS, grade

from tfcd.artifacts import digest

PLAN = "68664034e9aaae3a812c5020f75f4e5ff6d2afd6627ce32193ed1f9b01abff23"
PARENT = "afa2b59d8b3907b034f81a1a3686b59fbac1c072784b679fbe7344617c39ed2c"
TEST = (2026123001, 2026123101, 2027010101)
MODES = ("cut", "window", "alarm", "both", "group", "clock", "prefer", "assist", "fit", "agree")


def consistent(ids, losses):
    wrong = Counter()
    right = Counter()
    for p, v in zip(ids, losses, strict=True):
        if v == 1:
            wrong[p] += 1
        else:
            right[p] += 1
    users = set(ids)
    mixed = 1
    for p in users:
        mixed *= 4 ** wrong[p] + 4 ** right[p]
    n = wrong.total()
    return n > right.total() and (4**n) * (2 ** len(users)) > mixed


def direction(p, g):
    if abs(p) >= 2:
        return 1 if p > 0 else -1
    if abs(g) >= 8:
        return 1 if g > 0 else -1
    return 0


def propose(x, h, ids, y, ticks, pose):
    """At time t the most recent element of past is from t-1. Vectors start at 24."""
    last_clock = last_bell = 0
    last = {"fit": 0, "assist": 0}
    burst = {"fit": False, "assist": False}
    past = []
    out = {k: [] for k in MODES}
    for i, (a, v, p) in enumerate(zip(x, h, ids, strict=True)):
        if i:
            past.append(1 if x[i - 1] != y[i - 1] else -1)
        if i < 36:
            continue
        t = i + 24
        if t in ticks:
            last_bell = i
        if t >= 124 and (t - 60) % 64 == 0:
            last_clock = i

        def own(start, i=i, p=p):
            return sum(past[j] for j in range(max(0, start, i - 64), i) if ids[j] == p)

        part = own(0)
        smaller = own(last_bell)
        group = sum(past[-24:])
        recent = sum(past[max(i - 24, last_bell) :])
        sign = 1 if pose[i - 36] else -1
        w = direction(part, group)
        flip = sign == 1 and group >= 8
        calls = dict(
            cut=direction(smaller, group),
            window=w,
            alarm=sign,
            both=direction(smaller, recent),
            group=direction(part, recent),
            clock=direction(own(last_clock), group),
            prefer=1 if flip else w,
            agree=direction(smaller, group if sign * group > 0 else 0),
        )
        fit = sign == 1 and consistent(ids[i - 24 : i], past[-24:])
        for key, active in (("assist", flip), ("fit", fit)):
            if burst[key] != active:
                burst[key] = active
                last[key] = i
            calls[key] = 1 if active else direction(own(last[key]), group)
        for key, u in calls.items():
            out[key].append(v if u == 0 else a ^ int(u > 0))
    return out


def evaluate(offers, home, y, ids, ready):
    benefits = [int(a == b) - int(h == b) for a, h, b in zip(offers, home, y, strict=True)]
    if not ready:
        return [False] * len(benefits)
    return [v != 0 for v in account(benefits, ids, 1, "one")]


def summary(data, home, near):
    result = {}
    for name in MODES:
        a = {
            k: (max if k in ("floor", "episode") else sum)(seq)
            for k, seq in zip(FIELDS, zip(*(d[name] for d in data), strict=True), strict=True)
        }
        win = home + a["net"] >= max(home, near)
        safe = (
            win
            and a["loans"] > 0
            and a["floor"] <= 1
            and all(a[k] >= 0 for k in ("change", "stable", "later", "flipped"))
        )
        result[name] = dict(**a, scores_ok=win, passed=safe)
    return result


def one(inputs, side, cuts, world, mark):
    x, base, ids, order = inputs[side]
    y, member, regime = switch(ids, order, cuts, base, world)
    a = variants(*inputs[1 - side][:2], x)[0]
    (near, _), (home, _) = votes(x, np.array(y), x[:0], lengths=(48,))
    h = list(map(int, home))
    k = list(map(int, near))
    enabled, _, ticks, sign = monitor(a, y[24:], 8)
    mask = [int(u and v) for u, v in zip(member[60:], regime[60:], strict=True)]
    for values in (ids, y, a, h, k, mask):
        mark.update(bytes(values))
    calls = propose(a, h[24:], ids[24:], y[24:], ticks, sign)
    result = {}
    for name in MODES:
        used = evaluate(calls[name], h[60:], y[60:], ids[60:], enabled)
        mark.update(bytes(calls[name]))
        mark.update(bytes(used))
        result[name] = grade(used, a[36:], h[60:], ids[60:], y[60:], member[60:], mask, cuts)

    def correct(v):
        return sum(a == b for a, b in zip(v[60:], y[60:], strict=True))

    return int(enabled), correct(h), correct(k), result


def score(har):
    p = ROOT / "research/evidence/route-balance.json"
    demand(
        digest(p) == PARENT and digest(ROOT / "research/RECENT_SCOPE_PROTOCOL.md") == PLAN, "pinned plan"
    )
    old = json.loads(p.read_bytes())
    demand(digest(har) == old["har"], "source")
    groups = population(har)
    cells = {}
    for s in (*SEEDS, *TEST):
        streams = [draw(groups, s + j) for j in range(20)]
        for side, name in enumerate(GROUPS):
            for w in WORLDS:
                key = f"{s}/{name}/{w}"
                mark = hashlib.sha256()
                enabled, h, k, data = zip(
                    *(one(raw, side, cuts, w, mark) for raw, cuts in streams), strict=True
                )
                methods = summary(data, sum(h), sum(k))
                if s in SEEDS:
                    for base in ("window", "alarm"):
                        demand(methods[base] == old["cells"][key]["methods"][base], "parent")
                cells[key] = dict(
                    trace=mark.hexdigest(),
                    armed=sum(enabled),
                    home=sum(h),
                    knn=sum(k),
                    methods=methods,
                    primary=[x["cut"] for x in data],
                )
                print(key, sum(enabled), [k for k, v in methods.items() if v["passed"]], flush=True)
    return dict(
        schema="tfcd.recent-scope.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        test=list(TEST),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
