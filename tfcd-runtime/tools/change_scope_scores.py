"""Determine which change regions a received history can separate with one erroneous old or new answer."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand
from local_witness_scores import ROOT, cohorts
from outcome_range_scores import geometry, play, samples
from shared_return_scores import SCOPE

from tfcd.artifacts import digest

PLAN = "81562addb6c0304bde0d19d722ddb6b492ae181efcb5aa2450d87313b5234493"
PARENT = "0df78db519f18be43fc8a499750347cf8839511af45ed82640e100e570346ed7"
WORLD = ("fixed", "all", "zero", "one")
SOURCE = ("repeat", "near", "shared", "ideal_bank", "ignore_old")
COLUMNS = ["alarm", "early", "wrong", "void", "correct", "by8", "by42"]
TALLY = [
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


@lru_cache
def frame(rows, cols):
    # Each row chooses an external fault, each column a possible explanation.
    step = 8 * ((cols + 8) // 8)
    one = sum(1 << (j * step) for j in range(rows))
    high = one << cols
    band = (1 << cols) - 1
    return step, one, high, band, one * band


def matrix(assignment, paid, account=True):
    ticks = len(assignment)
    rows = 1 + ticks + paid
    cols = rows if account else 1 + ticks
    step, one, high, band, full = frame(rows, cols)
    masks = []
    for j, slot in enumerate(assignment):
        actual = band << ((1 + j) * step)
        possible = 1 << (1 + j)
        if paid:
            pos = 1 + ticks + int(slot)
            actual |= band << (step * pos)
            if account:
                possible |= 1 << pos
        masks.append(actual ^ (one * possible))
    return step, one, high, full, masks, rows, cols


def support(signals, group, pair, earliest=24):
    """For every fault row, last observable prefix length compatible with each explanation family."""
    step, one, high, full, changed, n, cols = pair
    quiet = full
    whole = zero = unit = 0
    counters = [0] * 4
    for j in range(len(group) - 1):
        same = changed[j] if signals[j] else full ^ changed[j]
        other = full ^ same
        allowed = quiet if j >= earliest else 0
        whole = (whole | allowed) & other
        zero = (zero | allowed) & (same if group[j] else other)
        unit = (unit | allowed) & (other if group[j] else same)
        quiet &= same
        for pos, bits in enumerate((quiet, whole | quiet, zero | quiet, unit | quiet)):
            # A spare high bit prevents a subtraction from borrowing across row boundaries.
            counters[pos] += (((bits | high) - one) & high) >> cols
    width = step // 8
    return np.stack(
        [np.frombuffer(x.to_bytes(width * n, "little")[::width], dtype="u1") for x in counters], axis=1
    )


def track(rows, k, truth, d):
    end = 120 - d
    order = np.sort(rows, axis=1)
    which = np.argmax(rows, axis=1)
    first = order[:, -2].astype(int) + d
    certain = (order[:, -1] > order[:, -2]) & (first < 120)
    lost = order[:, -1] < end
    declared = rows[:, 0] < end
    early = certain & (first < k)
    wrong = certain & (which != truth)
    ok = (~declared if truth == 0 else certain & (which == truth) & ~early) & ~lost
    good8 = (truth != 0) & ok & (first <= k + 8)
    good42 = (truth != 0) & ok & (first <= k + 42)
    flags = np.stack((declared, early, wrong, lost, ok, good8, good42))
    universal = np.r_[flags[:4].any(1), flags[4:].all(1)]
    return np.stack([flags[:, 0], universal]).astype(int), np.array([len(rows), *flags.sum(1)], int)


def control(rows, g, k, kind, d=4):
    # Only row zero (honest reports) drives these action comparisons.
    count = np.clip(np.arange(120) - d + 1, 0, None)
    remaining = count[:, None] <= rows[0]
    certain = remaining.sum(1) == 1
    mode = remaining.argmax(1)
    locked = remaining.sum(1) == 0
    reject = locked | certain
    scoped = locked | (certain & ((mode == 1) | (mode == 2 + g.astype(int))))
    reveal = (np.arange(120) >= k) & ((kind == 1) | (kind == 2 + g.astype(int)))
    demand(not np.any(scoped & ~reject), "eligibility")
    return np.stack([reject, scoped, reveal])


def contexts(tag, data, q):
    g0, reps = SCOPE[tag]
    x, y, _, _ = data
    mapping = []
    values = []
    for t, points in enumerate(q):
        b, i = divmod(t, 20)
        bank, labels, _ = hard.draw_balanced(
            x, y, np.random.default_rng([(g0 + b) * 20000 + 200 + i, 56])
        )
        demand(np.array_equal(points, bank[:120]) and b < reps, "reference input")
        dist = ((points[:, None] - bank[None, 120:168]) ** 2).sum(2)
        ids = dist.argmin(1)
        mapping.append(ids)
        values.append(labels[120 + ids])
    return np.stack(mapping), np.stack(values)


def accounts(actions, stops, y):
    h, c, pick = actions
    reject, limited, exposed = stops
    local = np.where(limited, h, pick)
    all_stop = np.where(reject, h, pick)
    oracle = np.where(exposed, h, pick)
    valid = np.arange(120) >= 24
    right = np.stack([a[:, valid] == y[:, valid] for a in (h, c, pick, all_stop, local, oracle)])
    scores = right.sum((1, 2))
    difference = right[4].astype(int)
    new = difference - right[2]
    comparison = difference - right[0]
    values = [
        right[0].size,
        *scores,
        ((local != h) & ~exposed).sum(),
        ((local != h) & exposed).sum(),
        (all_stop != pick).sum(),
        (local != pick).sum(),
        (new.cumsum(1).min(1) < 0).sum(),
        (comparison.cumsum(1).min(1) < 0).sum(),
        (new.sum(1) < 0).sum(),
        (comparison.sum(1) < 0).sum(),
    ]
    return list(map(int, values))


def explain(c, truth, k, assignment, bank, method):
    real = method not in ("ideal_bank", "ignore_old")
    nominal = truth if real else bank
    fee = 48 if method in ("near", "ideal_bank", "ignore_old") else 0
    older = truth if method == "repeat" else c if method == "shared" else bank
    p = matrix(assignment, fee, method != "ignore_old")
    output = []
    for j in range(4):
        shifted = (np.arange(120) >= k) & ((j == 1) | (j == 2 + c.astype(int)))
        label = nominal ^ shifted
        observed = label ^ older
        table = support(observed, c, p)
        if method in ("repeat", "ideal_bank"):
            demand(np.all(table[:, j] == 119), "compatible truth")
        output.append(table)
    return np.stack(output), np.count_nonzero(nominal != older)


def run(tag, data, previous):
    stamp, _, q, shared, _, targets, _, cuts = samples(tag, data)
    demand(stamp == previous["inputs"], "samples")
    n = len(q)
    assigned, bank = contexts(tag, data, q)
    target = targets[:, 0].astype(bool)
    regimes = (np.arange(120) >= cuts[:, None, None]) & (
        (np.arange(4)[:, None] == 1) | (np.arange(4)[:, None] == 2 + shared[:, None, :].astype(int))
    )
    truths = target[:, None] ^ regimes
    lookup = geometry(q, 4)
    choices = []
    for i in range(4):

        def report(t, action, i=i):
            return truths[:, i, t] == action

        h, pick, *_ = play(lookup, shared, report, 4, "unique", 1, 8)
        choices.append((h, shared, pick))
    output = {}
    for method in SOURCE:
        trace = hashlib.sha256()
        paths = []
        count = 0
        for i in range(n):
            table, unmatched = explain(
                shared[i], target[i], cuts[i], assigned[i], bank[i].astype(bool), method
            )
            count += int(unmatched)
            trace.update(table.tobytes())
            paths.append(table)
        combined = np.stack(paths)
        detail = {}
        for kind, world in enumerate(WORLD):
            metrics = {}
            for d in (1, 4):
                data0 = [track(r, k, kind, d) for r, k in zip(combined[:, kind], cuts, strict=True)]
                total, events = (np.sum(a, axis=0).tolist() for a in zip(*data0, strict=True))
                metrics[str(d)] = [total[0], total[1], events]
            if method in SOURCE[:3]:
                stops = np.stack(
                    [
                        control(r, g, k, kind)
                        for r, g, k in zip(combined[:, kind], shared, cuts, strict=True)
                    ],
                    axis=1,
                )
                metrics["actions"] = accounts(choices[kind], stops, truths[:, kind])
                trace.update(stops.tobytes())
            detail[world] = metrics
        output[method] = dict(violations=count, trace=trace.hexdigest(), worlds=detail)
    return dict(count=n, inputs=stamp, results=output)


def score(har, wisdm):
    folder = ROOT / "research"
    parent = folder / "evidence/outcome-range.json"
    demand(digest(folder / "CHANGE_SCOPE_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "plan")
    demand(
        digest(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and digest(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    old = json.loads(parent.read_bytes())["panels"]
    panels = {}
    for tag, values in cohorts(har, wisdm):
        result = run(tag, values, old[tag])
        panels[tag] = result
        print(tag, [result["results"][m]["worlds"]["all"]["4"][1] for m in SOURCE], flush=True)
    return dict(
        schema="tfcd.change-scope.v1",
        protocol=PLAN,
        parent=PARENT,
        labels=COLUMNS,
        scores=TALLY,
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "output")
    result = score(args.har, args.wisdm)
    with args.output.open("x") as f:
        f.write(
            json.dumps(result, sort_keys=True, separators=(",", ":"))
            .replace(',"worlds":', ',\n"worlds":')
            .replace('{"1":', '{\n"1":')
            + "\n"
        )
