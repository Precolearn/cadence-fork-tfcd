"""Countercheck forward assignment by grouping answer logs and settling issued choices."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

from check_live_context import CAPS, ROOT, TRACKS, check

from tfcd.artifacts import digest

PEOPLE = (1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30)
FIELDS = ["net", "raw", "borrow", "first", "first_loss", "down", "nonlocal", "training"]
LABELS = [
    "own",
    "three",
    "pair",
    "pooled",
    *[f"other{x}" for x in range(1, 21)],
    *[f"block{x}" for x in range(1, 10)],
]


def block(ids, shift):
    out = []
    for j in range(0, len(ids), 10):
        item = ids[j : j + 10]
        out.extend(item[shift:] + item[:shift])
    return out


def aggregate(rows):
    return list(map(sum, zip(*rows, strict=True)))


def group(ids, table):
    indices = defaultdict(list)
    for t, k in enumerate(ids):
        indices[k].append(t)
    return {k: [table[j] for j in indices[k]] for k in PEOPLE}


def hindsight(ids, table):
    score = 0
    for personal in group(ids, table).values():
        values = [0]
        for column in zip(*personal, strict=True):
            if min(accumulate(column)) >= -1:
                values.append(sum(column))
        score += max(values)
    return score


def top(totals, limit=1):
    best = max(totals, default=0)
    return totals.index(best) if best >= limit else 0


def plans(ids, sample):
    totals = {k: aggregate(rows) or [0] * len(sample[0]) for k, rows in group(ids, sample).items()}
    pool = top(aggregate(sample))
    picks = {k: top(v) for k, v in totals.items()}
    yield picks, totals
    yield {k: top(v, 3) for k, v in totals.items()}, totals
    yield {k: top(v[:2]) for k, v in totals.items()}, totals
    yield dict.fromkeys(PEOPLE, pool), totals
    for i in range(1, len(PEOPLE)):
        yield {k: picks[r] for k, r in zip(PEOPLE, PEOPLE[i:] + PEOPLE[:i], strict=True)}, totals
    for i in range(1, 10):
        yield {k: top(aggregate(v)) for k, v in group(block(ids, i), sample).items()}, totals


def execute(who, truth, columns, chosen):
    earned = dict.fromkeys(chosen, 0)
    spent = set()
    paid = first_loss = outside = 0
    mac = bytearray()
    for i, user in enumerate(who):
        head = chosen[user]
        h = columns[0][i]
        a = columns[head][i]
        choice = a if earned[user] >= 0 else h
        # Reconstruct all wins from a single observation, after committing.
        receipt = choice == truth[i]
        local = int(receipt == (choice == h))
        delta = int(receipt) - local
        outside += int(receipt == (choice == a)) - local
        if choice != h:
            paid += 1
            if user not in spent:
                first_loss += int(not receipt)
            spent.add(user)
            earned[user] += delta
            check(earned[user] >= -1, "owner floor")
        mac.append(1 + delta)
    return mac, [
        sum(earned.values()),
        outside,
        paid,
        len(spent),
        first_loss,
        sum(x < 0 for x in earned.values()),
        sum(x > 0 for x in chosen.values()),
    ]


def audit(row, model, mark):
    p = row["paths"][model]
    cols = [p["home"], p["default"], *p["banks"]]
    y = row["truth"]
    ids = row["owners"][60:]
    check(len(ids) == 620 and len(cols) == CAPS[model] + 2 and set(ids) <= set(PEOPLE), "stream")
    table = [[int(c[t] == y[t]) - int(cols[0][t] == y[t]) for c in cols] for t in range(60, 680)]
    choices = []
    suffix = [s[370:] for s in cols]
    decisions = bytearray()
    for chosen, scores in plans(ids[:310], table[:310]):
        mark.update(bytes(chosen[k] for k in PEOPLE))
        trace, m = execute(ids[310:], y[370:], suffix, chosen)
        decisions.extend(trace)
        choices.append([*m, sum(scores[k][chosen[k]] for k in PEOPLE)])

    mark.update(decisions)

    def count(start, end, s):
        return sum(s[t] == y[t] for t in range(start, end))

    a, b, c, d = [
        count(left, right, v) for left, right in [(60, 370), (370, 680)] for v in (cols[0], row["knn"])
    ]
    bounds = [hindsight(block(ids, j), table) for j in range(10)]
    net = [m[0] for m in choices]
    return (
        [a, b, c, d, hindsight(ids[310:], table[310:]), *bounds],
        choices,
        [net[0], net[3], sum(net[4:24]), sum(net[24:])],
    )


def combine(items):
    pre, kpre, h, k, last, *limits = aggregate([q[0] for q in items])
    totals = [aggregate(col) for col in zip(*(q[1] for q in items), strict=True)]
    x = totals[0][0]
    ok = x >= 0 and h + x >= k and x >= totals[3][0]
    for subset in (totals[4:24], totals[24:]):
        ok &= sum(x - v[0] for v in subset) > 0
    return dict(
        before=[pre, kpre],
        home=h,
        knn=k,
        late=last,
        oracle=limits,
        tests=totals,
        pairs=[a[:6] + b for a, _, b in items],
        passed=ok,
    )


def verify(folder, report):
    parent = ROOT / "research/evidence/live-context.json"
    ref = json.loads(parent.read_bytes())
    path = folder / "live.gz"
    check(
        digest(path) == ref["trace"]["ledger"]
        and json.loads((folder / "live.json").read_bytes()) == ref["trace"],
        "ledger",
    )
    cells = {}
    with gzip.open(path, "rt") as f:
        for track in TRACKS:
            for w in ["reversing", "fixed"]:
                label = track + "/" + w
                dig = hashlib.sha256()
                out = {k: [] for k in CAPS}
                for j in range(20):
                    row = json.loads(next(f))
                    check((row["track"], row["world"], row["index"]) == (track, w, j), "identity")
                    for k in CAPS:
                        out[k].append(audit(row, k, dig))
                arms = {k: combine(entries) for k, entries in out.items()}
                for k, v in arms.items():
                    old = ref["cells"][label]["arms"][k]
                    check(
                        v["oracle"][0] + old["home"] == old["ceilings"][-5], "unchanged in-sample bound"
                    )
                cells[label] = dict(arms=arms, trace=dig.hexdigest())
                check(report["cells"][label] == cells[label], label)
                print(label, flush=True)
        check(not f.read(), "trailing rows")
    check(
        report
        == dict(
            schema="tfcd.person-match.v1",
            protocol=digest(ROOT / "research/PERSON_MATCH_PROTOCOL.md"),
            parent=digest(parent),
            cells=cells,
            fields=FIELDS,
            methods=LABELS,
        ),
        "complete",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    verify(a.folder, json.loads(a.output.read_bytes()))
    print("Verified split histories, 33 assignments, per-person actions, and hindsight controls.")
