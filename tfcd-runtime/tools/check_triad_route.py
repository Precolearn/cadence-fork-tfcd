"""Rebuild the disjoint cohorts, local history, donor controls and issued-answer ledger."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_bank_count import nearest
from check_cohort_alarm import packet, read
from check_context_lock import ROOT, check

from tfcd.artifacts import digest

PLAN = ROOT / "research/TRIAD_ROUTE_PROTOCOL.md"
PRIOR = ROOT / "research/evidence/issued-history.json"
FIRST = (2027010401, 2027010501, 2027010601, 2027010901, 2027011001, 2027011101)
NEW = list(range(2027260101, 2027260701, 100))
KEYS = ["S", "U", "D", "G", "P"]


def fitted(x, y, q):
    mat = np.column_stack([x, np.ones(len(x))])
    w = np.linalg.lstsq(np.vstack((mat, np.eye(5)[:4])), np.r_[y, np.zeros(4)], rcond=None)[0]
    return (q @ w[:4] + w[4] >= 0.5).astype(int)


def sources(pair, index, key):
    x, y = pair[index][:2]
    z, v = pair[1 - index][:2]
    order = np.arange(24)
    np.random.default_rng([key, 843, index]).shuffle(order)
    q = x[60:]
    return [
        fitted(z[:24], v[:24], q),
        fitted(x[24:48], y[24:48], q),
        fitted(x[:24], y[:24], q),
        fitted(z[:24], v[order], q),
        fitted(np.r_[x[:24], z[:24]], np.r_[y[:24], v[:24]], q),
    ]


def memory(x, y):
    # Slots of the live 24-row ring for each query, ordered by physical slot.
    end = np.arange(60, 680)[:, None]
    slot = np.arange(24)
    row = end - 1 - (end - 1 - slot) % 24
    unit = x / np.linalg.norm(x, axis=1)[:, None]
    sim = (unit[row] * unit[60:, None]).sum(2)
    best = np.argsort(-sim, axis=1, kind="stable")[:, :3]
    magnitude = np.maximum(np.take_along_axis(sim, best, axis=1) - 0.7, 0.0)
    signs = 2 * y[np.take_along_axis(row, best, axis=1)].astype(int) - 1
    return (magnitude * signs).sum(1) > 0


def history(candidate, local, answer):
    value = 0
    takes = False
    budget = 1
    codes = bytearray()
    free = bytearray()
    sent = bytearray()
    truth = bytearray()
    for c, h, y in zip(candidate, local, answer, strict=True):
        intend = (c != h) and takes
        issue = intend and budget > 0
        act = c if issue else h
        reward = act == y
        seen = act if reward else 1 - act
        codes.append(int(intend) + 2 * int(issue))
        free.append(c if intend else h)
        sent.append(act)
        truth.append(seen)
        if c != h:
            if issue:
                budget += 1 if reward else -1
            value = min(2, max(0, value + (1 if c == seen else -1)))
            if value != 1:
                takes = value == 2
    check(budget >= 0 and list(truth) == list(answer), "recoverable")
    return codes, free, sent, truth


def score_one(output, y, k, r, b, window, mark):
    flags, free, sent, seen = history(output, b, y)
    for v in [output, flags, free, sent, seen]:
        mark.update(bytes(v))
    cases = [[0] * 5 for _ in range(3)]
    gain = net = lo = raw_low = changes = early = 0
    for t, (x, z, u, v) in enumerate(zip(output, b, sent, free, strict=True)):
        if x == z:
            continue
        row = cases[0 if k[t] == r[t] else (1 if z == k[t] else 2)]
        row[0] += 1
        row[4] += int(flags[t] == 1)
        inc = 1 if x == y[t] else -1
        if v != z:
            gain += inc
            raw_low = min(raw_low, gain)
        if u != z:
            net += inc
            lo = min(net, lo)
            row[1] += 1
            row[2 + int(inc < 0)] += 1
            changes += 1
            early += inc * window[t]
    check(lo >= -1 and net == sum(c[2] - c[3] for c in cases), "safety")
    return [gain, raw_low, net, lo, changes, int(net == -1), early, net - early], cases


def measure(group, index, regime):
    mark = hashlib.sha256()
    baseline = [0] * 5
    results = []
    classes = np.zeros((5, 3, 5), int)
    for cuts, pair, model in group:
        x, ref, users, permutation = pair[index]
        n = [0, len(permutation), 1, len(permutation) // 2][regime]
        affected = np.isin(users, permutation[:n])
        switched = np.searchsorted(cuts, np.arange(680), side="right") % 2
        labels = ref ^ (affected * switched)
        y = labels[60:].tolist()
        k = nearest(x, labels, 48).astype(int).tolist()
        h = memory(x, labels).astype(int).tolist()
        r = model[2]
        flags, b, _, _ = history(r, k, y)
        window = [int(regime != 0 and any(0 <= t - c < 42 for c in cuts)) for t in range(60, 680)]
        for v in [users[60:].tolist(), y, h, k, r, flags, b, window]:
            mark.update(bytes(v))
        for j, c in enumerate([h, k, r, b, model[0]]):
            baseline[j] += sum(a == t for a, t in zip(c, y, strict=True))
        current = []
        for j, v in enumerate(model):
            row, count = score_one(v, y, k, r, b, window, mark)
            current.append(row)
            classes[j] += np.asarray(count)
        results.append(current)
    totals = []
    for method in zip(*results, strict=True):
        totals.append(
            [(min if i in (1, 3) else sum)(col) for i, col in enumerate(zip(*method, strict=True))]
        )
    paths = [[r[2] for r in one] for one in results]
    delta = {}
    for j, key in enumerate(KEYS[1:], 1):
        wins = [d[0] - d[j] for d in paths]
        delta[key] = [sum(v > 0 for v in wins), wins.count(0), sum(v < 0 for v in wins)]
    row = totals[0]
    value = baseline[3] + row[2]
    good = row[4] > 0 and row[3] >= -1 and all(value >= baseline[i] for i in (0, 1, 3))
    better = all(row[2] > totals[i][2] for i in (1, 2, 3))
    saved = bool(classes[0, 0, 2] > classes[0, 0, 3])
    return dict(
        trace=mark.hexdigest(),
        base=baseline,
        totals=totals,
        classes=classes.tolist(),
        paths=paths,
        paired=delta,
        floor=good,
        beats_controls=better,
        rescue=saved,
        passed=good and better and saved,
    )


def verify(har, report):
    original = json.loads(PRIOR.read_bytes())
    records = json.loads(report.read_bytes())
    data = read(har)
    seen = set()
    cells = {}
    for start in (*FIRST, *NEW):
        trials = [packet(data, start + i) for i in range(20)]
        for i, side in enumerate(("train", "test")):
            rows = []
            for j, (cuts, pair) in enumerate(trials):
                token = hashlib.sha256(pair[i][0].tobytes()).hexdigest()
                check(token not in seen, "duplicate track")
                seen.add(token)
                rows.append((cuts, pair, [v.tolist() for v in sources(pair, i, start + j)]))
            for index, world in enumerate(("fixed", "all", "one", "minor")):
                key = f"{start}/{side}/{world}"
                result = measure(rows, i, index)
                if start in FIRST:
                    prior = original["cells"][key]
                    check(result["base"][:2] == [prior["home"], prior["knn"]], "baseline")
                check(result == records["cells"][key], "reissued " + key)
                cells[key] = result
        print(start, flush=True)
    expected = dict(
        schema="tfcd.triad-route.v1",
        protocol=digest(PLAN),
        parent=digest(PRIOR),
        har=digest(har),
        added=NEW,
        order=KEYS,
        basic=["H", "K", "R", "B", "S"],
        fields=["free", "uncapped_low", "paid", "low", "changed", "stopped", "near", "away"],
        kinds=["both", "kept_K", "kept_R"],
        counts=["offered", "taken", "rescued", "harmed", "blocked"],
        cells=cells,
    )
    check(expected == records and len(seen) == 480, "coverage")
    print("Verified 480 distinct draw identifiers, 96 panels and 5,952,000 issued comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
