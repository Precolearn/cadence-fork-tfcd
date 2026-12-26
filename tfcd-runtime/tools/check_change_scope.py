"""Rebuild partner assignments and bound every candidate by its second unexplained difference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_local_witness import datasets
from check_outcome_range import original_clock, prediction, trace
from check_validity import ROOT, require, sha

PLAN = "81562addb6c0304bde0d19d722ddb6b492ae181efcb5aa2450d87313b5234493"
PARENT = "0df78db519f18be43fc8a499750347cf8839511af45ed82640e100e570346ed7"
LABELS = ["alarm", "early", "wrong", "void", "correct", "by8", "by42"]
SCORES = [
    "steps",
    "H",
    "C",
    "recent",
    "withdraw",
    "scoped",
    "revealed",
    "outside",
    "inside",
    "cancel_all",
    "cancel_some",
    "debt_recent",
    "debt_H",
    "trails_recent",
    "trails_H",
]
CONDITIONS = ["repeat", "near", "shared", "ideal_bank", "ignore_old"]
SCENARIOS = ["fixed", "all", "zero", "one"]


def encode(bits):
    return sum(1 << i for i, b in enumerate(bits) if b)


def latest(residual, slots, cutoff):
    if not residual:
        return cutoff
    first = residual & -residual
    # One new error can erase the first mismatch. An old error must erase its entire block.
    a = residual ^ first
    if not a:
        return cutoff
    stop = (a & -a).bit_length() - 1
    if slots:
        b = residual ^ slots[first.bit_length() - 1]
        if not b:
            return cutoff
        stop = max(stop, (b & -b).bit_length() - 1)
    return min(cutoff, stop)


def admissible(signal, g, anchor, banks=0, allow_old=True, seed=24):
    n = len(g)
    ones = encode(g)
    raw = encode(signal)
    values = (1 << n) - 1
    blocks = [0] * banks
    if banks:
        for j, a in enumerate(anchor):
            blocks[a] |= 1 << j
    zones = [blocks[j] for j in anchor] if banks and allow_old else []
    queries = []
    for allowed in (values, values ^ ones, ones):
        queries.append([(j, (-1 << j) & allowed) for j in range(seed, n) if (allowed >> j) & 1])
    result = []
    for flip in [0, *[1 << k for k in range(n)], *blocks]:
        tape = raw ^ flip
        still = latest(tape, zones, n - 1)
        best = [still]
        for shifts in queries:
            high = still
            for first, pattern in shifts:
                if first > still or high == n - 1:
                    break
                alive = latest(tape ^ pattern, zones, n - 1)
                if alive > high:
                    high = alive
            best.append(high)
        result.append(best)
    return np.asarray(result, dtype="u1")


def classify(tab, cut, kind, delay):
    # A given cause can disappear but cannot come back once the no-change family is gone.
    n = 120 - delay
    rows = tab.astype(int)
    top = rows.max(1)
    who = rows.argmax(1)
    before = np.where(np.arange(4) == who[:, None], -1, rows).max(1)
    settled = before < np.minimum(top, n)
    possible = rows >= n
    good = (
        possible[:, 0]
        if kind == 0
        else ((possible.sum(1) == 1) & possible[:, kind] & (before >= cut - delay))
    )
    metrics = np.column_stack(
        (
            ~possible[:, 0],
            settled & (before < cut - delay),
            settled & (who != kind),
            ~possible.any(1),
            good,
            good & (before <= cut + 8 - delay) & (kind > 0),
            good & (before <= cut + 42 - delay) & (kind > 0),
        )
    )
    worst = np.where(np.arange(7) < 4, metrics.max(0), metrics.min(0))
    return np.r_[metrics[0], worst, len(rows), metrics.sum(0)].astype(int)


def gates(tape, g, cut, kind):
    reject = np.zeros(120, bool)
    specific = np.zeros(120, bool)
    for j in range(120):
        visible = [code for code, limit in enumerate(tape[0].tolist()) if limit >= j - 3]
        if not visible:
            reject[j] = specific[j] = True
        elif len(visible) == 1:
            require(visible[0] != 0, "lone stable cause")
            reject[j] = True
            specific[j] = visible[0] in (1, 2 + int(g[j]))
    truth = np.array([t >= cut and kind in (1, 2 + int(x)) for t, x in enumerate(g)])
    return np.stack([reject, specific, truth])


def gain(actions, truth, masks):
    h, c, a = actions
    full, narrow, true = masks
    results = [h, c, a, np.where(full, h, a), np.where(narrow, h, a), np.where(true, h, a)]
    hits = (np.array(results)[:, :, 24:] == truth[:, 24:]).astype(int)
    score = hits.sum((1, 2)).tolist()
    relative = hits[4] - hits[[2, 0]]
    moves = results[4] != h
    costs = np.r_[
        (moves & ~true).sum(),
        (moves & true).sum(),
        (results[3] != a).sum(),
        (results[4] != a).sum(),
        (relative.cumsum(2) < 0).any(2).sum(1),
        (relative.sum(2) < 0).sum(1),
    ]
    return [hits[0].size, *score, *costs.tolist()]


def draws(prior, x, y, p, shared):
    ids = sorted(set(p.tolist()))
    stamp = hashlib.sha256()
    rows = []
    for group in range(prior.start + 48, prior.stop + 48):
        for i in range(20):
            rng = np.random.default_rng((20000 * group + 200 + i, 56))
            got = rng.permutation(
                np.hstack([rng.choice(np.flatnonzero(y == v), 340, replace=False) for v in (0, 1)])
            )
            sample = got[:120]
            q = x[sample].astype("<f8")
            saved = got[120:168]
            dist = sum((q[:, j, None] - x[saved, j]) ** 2 for j in range(4))
            ix = dist.argsort(axis=1, kind="stable")[:, 0]
            person = bytes(ids.index(k) for k in p[sample])
            k = int(np.random.default_rng((25123339, group, i)).integers(40, 61))
            age = np.arange(120) - k
            goal = y[sample]
            stamp.update(bytes([group, i, k]) + q.tobytes() + person)
            for span in ((0, 0, 120, 8, 20, 36, 0, 120), (0, 1, 120, 8, 20, 36, 8, 0)):
                stamp.update(
                    np.asarray([goal ^ ((age >= 0) & (age < width)) for width in span], "u1").tobytes()
                )
            rows.append((q, goal, shared[sample], k, ix, y[saved][ix]))
    return stamp.hexdigest(), tuple(map(np.stack, zip(*rows, strict=True)))


def verify_set(name, tag, values, expected):
    q, y, shared, k, old, oldlabel = values
    c = shared.astype(bool)
    n = len(k)
    still = y.astype(bool)
    real = tag in CONDITIONS[:3]
    assume_old = tag in ("near", "ideal_bank", "ignore_old")
    base = still if real else oldlabel.astype(bool)
    prior = oldlabel.astype(bool) if assume_old else still if tag == "repeat" else c
    budget = 48 if assume_old else 0
    regions = [np.zeros_like(c), np.ones_like(c), ~c, c]
    targets = [base ^ (g & (np.arange(120) >= k[:, None])) for g in regions]
    wire = hashlib.sha256()
    tapes = []
    for i in range(n):
        tab = [
            admissible(goal[i] ^ prior[i], c[i], old[i], budget, tag != "ignore_old") for goal in targets
        ]
        wire.update(np.asarray(tab).tobytes())
        tapes.append(tab)
    worlds = {}
    if real:
        lookup = original_clock(q, 4)
    for j, kind in enumerate(SCENARIOS):
        cases = [row[j] for row in tapes]
        item = {}
        for d in (1, 4):
            sums = np.sum(
                [classify(tab, t, j, d) for tab, t in zip(cases, k, strict=True)], axis=0
            ).tolist()
            item[str(d)] = [sums[:7], sums[7:14], sums[14:]]
        if real:
            masks = np.stack([gates(tab, g, t, j) for tab, g, t in zip(cases, c, k, strict=True)], axis=1)
            wire.update(masks.tobytes())
            h = prediction(lookup, targets[j])
            action = trace(h, c, targets[j], "unique", 1, 8, 4)[1]
            item["actions"] = gain((h, c, action), targets[j], masks)
        require(item == expected["worlds"][kind], f"{name} {tag} {kind} statistics")
        worlds[kind] = item
    result = dict(violations=int(np.count_nonzero(base != prior)), trace=wire.hexdigest(), worlds=worlds)
    require(result == expected, f"{name} {tag} trace")
    print(name, tag, "checked", flush=True)
    return result


def verify(har, wisdm, report):
    parent = ROOT / "research/evidence/outcome-range.json"
    require(sha(ROOT / "research/CHANGE_SCOPE_PROTOCOL.md") == PLAN and sha(parent) == PARENT, "inputs")
    require(
        sha(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and sha(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    expected = json.loads(report.read_bytes())
    archive = json.loads(parent.read_bytes())
    panels = {}
    for name, *data in datasets(har, wisdm):
        stamp, values = draws(*data)
        previous = archive["panels"][name]
        require(stamp == previous["inputs"], "samples")
        tests = {
            tag: verify_set(name, tag, values, expected["panels"][name]["results"][tag])
            for tag in CONDITIONS
        }
        panels[name] = dict(count=len(values[0]), inputs=stamp, results=tests)
    require(
        expected
        == dict(
            schema="tfcd.change-scope.v1",
            protocol=PLAN,
            parent=PARENT,
            labels=LABELS,
            scores=SCORES,
            panels=panels,
        ),
        "summary",
    )
    print(
        "Checked every possible switch family, early and late declarations, failed premises and paired vetoes."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "report"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
