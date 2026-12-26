"""Verify the feedback clock and the exact conditional controls from source indices."""

import argparse
import gzip
import hashlib
import json
import math
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, check
from check_issued_outcome import possible, table
from check_shared_alert_replay import ORDER, PRIOR
from check_shifted_delay import LAYOUT
from check_single_fault import base_mask

from tfcd.artifacts import digest, fixture


@lru_cache(maxsize=4096)
def chance(size, keep, wrong):
    # Draw the locations of the wrong elements among kept and discarded slots.
    check(0 <= keep <= size and 0 <= wrong <= size, "support")
    hit = sum(math.comb(keep, k) * math.comb(size - keep, wrong - k) for k in range(2, wrong + 1))
    return Fraction(hit, math.comb(size, wrong))


def ledger(row, index, case):
    phase, i = (1, 17) if index >= 80 else divmod(index, 20)
    missing = 8 if index == 81 else -1
    check(list(row[:3]) == [min(index, 80), i, missing + 1], "header")
    issued, q, _, kept, again, outcome, applied = table(row[3:598])[0]
    _, x, y = fixture()
    cuts = LAYOUT[0] if index >= 80 else [160, 300, 420, 560]
    labels = (x[i, :, 1] > x[i, :, 0]) ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1)
    check(index >= 80 or np.array_equal(labels, y[i]), "base case")
    expected = base_mask(phase, i, True)
    admitted = []
    reported = []
    flags = []
    for t, word in enumerate(row[598:]):
        check(word < 128 and word % 2 == issued[t], "action identity")
        active = len(admitted) >= 2 and admitted[1] <= t - 5
        check((word >= 64) == active and (active or word in [0, 63]), "cold")
        flags.append([(word >> k) & 1 for k in range(6)])
        check(q[t] == expected[t], "request")
        if t >= 676 or t == missing or not q[t]:
            check(not any((kept[t], again[t], outcome[t], applied[t])), "absence")
            continue
        reported.append(t)
        ok = issued[t] == labels[t]
        if not ok:
            expected[t + 5 : t + 7] = True
        yes = possible("matched", issued[t], 1, again[t])
        no = possible("matched", issued[t], 0, again[t])
        check((yes >= 0) == (no >= 0) == bool(kept[t]), "label flip")
        check(outcome[t] == ok and applied[t] == (kept[t] and ok), "scored once")
        if kept[t]:
            admitted.append(t)
    if missing < 0:
        check(
            case["normal"][1:4] == [int((issued == labels).sum()), int(q.sum()), len(admitted)], "balance"
        )
    return flags, labels.tolist(), set(reported), set(admitted)


def window(indices, t):
    return (j for j in range(max(0, t - 12), t - 4) if j in indices)


def score(flags, labels, replies, kept):
    all_times = set(range(680))
    misses = {i for i, row in enumerate(flags) if row[0] != labels[i]}
    different = [{t for t, r in enumerate(flags) if r[k] != r[0]} for k in range(1, 6)]
    groups = [all_times, replies, kept, all_times - replies, replies - kept]
    by_cell = [
        {t for t, (j, l0, h, *_) in enumerate(flags) if 2 * (j != l0) + (j != h) == k} for k in range(4)
    ]

    def balance(s):
        return [len(s - misses), len(s & misses)]

    def cells(s):
        return [balance(s & m) for m in by_cell]

    def trades(s):
        return [balance(s & m) for m in different]

    def expected(weights):
        a = sum(weights)
        b = sum(weights[i] for i in misses)
        contrasts = [sum(weights[i] * (1 if i in misses else -1) for i in s) for s in different[:2]]
        return [round(float(v), 9) for v in [a, b, *contrasts]]

    alerts = []
    for ids in (replies, kept):
        on = set()
        density = [[0, 0, 0] for _ in range(9)]
        for t in range(680):
            prev = set(window(ids, t))
            active = int(len(prev & misses) > 1)
            if active:
                on.add(t)
            row = density[len(prev)]
            row[0] += 1
            row[1] += active
            row[2] += active * (t in misses)
        alerts.append(
            dict(
                hit=balance(on),
                quiet=balance(all_times - on),
                on=cells(on),
                off=cells(all_times - on),
                trades=trades(on),
                density=density,
                first=[min((on & s) - misses, default=None) for s in different[:2]],
                blind=expected([Fraction(len(on), 680)] * 680),
            )
        )
    weights = [chance(len(replies), len(kept), len(set(window(replies, t)) & misses)) for t in range(680)]
    start = sorted(kept)[1] + 5
    return dict(
        active=680 - start,
        counts=list(map(balance, groups)),
        cells=list(map(cells, groups)),
        trades=list(map(trades, groups)),
        alerts=alerts,
        uniform=expected(weights),
    )


def add(data):
    if isinstance(data[0], list):
        return [add(v) for v in zip(*data, strict=True)]
    if isinstance(data[0], float):
        return round(math.fsum(data), 9)
    return sum(data)


def total(rows):
    summary = {
        key: add([r[key] for r in rows]) for key in ("active", "counts", "cells", "trades", "uniform")
    }
    panels = []
    for i in range(2):
        marks = [r["alerts"][i] for r in rows]
        book = {
            key: add([v[key] for v in marks])
            for key in ("hit", "quiet", "on", "off", "trades", "density", "blind")
        }
        delta = [[b - a for a, b in p["trades"][:2]] for p in marks]
        phases = [add(delta[j : j + 20]) for j in range(0, len(delta), 20)]
        helped = [sum(d > 0 for d in line) for line in zip(*delta, strict=True)]
        harmed = [sum(d < 0 for d in line) for line in zip(*delta, strict=True)]
        first = [
            min(
                ([j, b["first"][t]] for j, b in enumerate(marks) if b["first"][t] is not None),
                default=None,
            )
            for t in range(2)
        ]
        panels.append(dict(**book, harmed=harmed, helped=helped, phases=phases, first=first))
    swing = sum(d[0] for d in panels[0]["phases"])
    possible_trial = swing > max(0, panels[0]["blind"][2]) and min(d[0] for d in panels[0]["phases"]) >= 0
    return dict(**summary, alerts=panels, worth_testing=possible_trial)


def verify(folder, report):
    old = json.loads(PRIOR.read_bytes())
    parent = digest(PRIOR)
    contract = digest(ROOT / "research/SHARED_ALERT_PROTOCOL.md")
    book = json.loads(report.read_bytes())
    rows = {}
    h = hashlib.sha256()
    with gzip.open(folder / "decisions.gz", "rb") as tape:
        for key in ORDER:
            group = []
            for i in range(82):
                row = tape.read(1278)
                check(len(row) == 1278, "record")
                h.update(row)
                record = score(*ledger(row, i, old["late"][key][min(i, 80)]))
                check(record == book["rows"][key][i], f"record {key} {i}")
                group.append(record)
            rows[key] = group
        check(not tape.read(1), "tail")
    metadata = dict(
        schema="tfcd.alert-decisions.v1",
        protocol=contract,
        parent=parent,
        keys=ORDER,
        labels=["mixed", "no_shared", "fallback", "no_motor", "ring", "no_ring", "active"],
        archive=digest(folder / "decisions.gz"),
        trace=h.hexdigest(),
    )
    check(metadata == json.loads((folder / "receipt.json").read_bytes()), "metadata")
    expected = dict(
        schema="tfcd.shared-alert.v1",
        protocol=contract,
        parent=parent,
        tape=metadata,
        rows=rows,
        normal={k: total(v[:81]) for k, v in rows.items()},
        stress={k: total(v[81:]) for k, v in rows.items()},
    )
    check(expected == book, "all decisions")
    print("Verified 167280 positions, causal windows, inverted feedback and finite-population controls.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.folder, args.report)
