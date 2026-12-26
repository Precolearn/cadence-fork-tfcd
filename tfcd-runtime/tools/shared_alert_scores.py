"""Compare a fixed causal alert to two offline equal-count controls on the issued tape."""

import argparse
import gzip
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from shared_alert_eval import BASE, DESIGN, KEYS, LABELS, PARENT, PLAN, TRIALS
from switch_outage_eval import shifted

from tfcd.artifacts import digest, fixture


def unpack(raw):
    demand(len(raw) == 1278, "record width")
    header = list(raw[:3])
    ledger = (
        np.unpackbits(np.frombuffer(raw[3:598], "u1"), bitorder="little").reshape(7, 680).astype(bool)
    )
    labels = (
        np.unpackbits(np.frombuffer(raw[598:], "u1"), bitorder="little").reshape(680, 8).T.astype(bool)
    )
    demand(not labels[-1].any() and np.array_equal(ledger[0], labels[0]), "issued")
    return header, ledger, labels[:-1]


def blocks(folder, book):
    path = folder / "decisions.gz"
    demand(digest(DESIGN) == PLAN and digest(BASE) == PARENT, "design")
    demand(
        book
        == dict(
            schema="tfcd.alert-decisions.v1",
            protocol=PLAN,
            parent=PARENT,
            keys=list(KEYS),
            labels=list(LABELS),
            archive=digest(path),
            trace=book["trace"],
        ),
        "archive",
    )
    trace = hashlib.sha256()
    with gzip.open(path, "rb") as tape:
        for name in KEYS:
            for index in [*range(81), 80]:
                raw = tape.read(1278)
                trace.update(raw)
                yield name, index, *unpack(raw)
        demand(not tape.read(1) and trace.hexdigest() == book["trace"], "tape")


def recent(e):
    return np.convolve(e, [0] * 5 + [1] * 8)[: len(e)]


@lru_cache(maxsize=16384)
def thin(n, k, e):
    demand(0 <= k <= n and 0 <= e <= min(8, n), "finite population")
    if e < 2:
        return 0.0
    total = math.comb(n, k)
    skip = math.comb(n - e, k) + (e * math.comb(n - e, k - 1) if k else 0)
    return (total - skip) / total


def pair(mask, wrong):
    return [int((mask & ~wrong).sum()), int((mask & wrong).sum())]


def split(mask, wrong, flags):
    j, local, h = flags[:3]
    return [
        pair(mask & ((local != j) == a) & ((h != j) == b), wrong)
        for a in [False, True]
        for b in [False, True]
    ]


def votes(mask, wrong, flags):
    return [pair(mask & (v != flags[0]), wrong) for v in flags[1:6]]


def read_history(ledger, labels, y, fault):
    j, asked, _, used, other, right, paid = ledger
    n2 = asked.copy()
    n2[676:] = False
    if fault >= 0:
        demand(n2[fault], "fault site")
        n2[fault] = False
    wrong = j != y
    demand(np.array_equal(right, n2 & ~wrong) and not (other & ~n2).any(), "outcome")
    demand(np.array_equal(used, n2 & (j == other)) and np.array_equal(paid, used & right), "matched")
    prior = np.cumsum(np.r_[np.zeros(5, int), used])[:680]
    active = labels[-1]
    demand(np.array_equal(active, prior >= 2) and np.all(labels[1:6, ~active] == j[~active]), "cold")
    return wrong, n2, used


def weighted(rate, wrong, flags):
    return [
        round(float(rate.sum()), 9),
        round(float(rate[wrong].sum()), 9),
        *[
            round(float(rate[(v != flags[0]) & wrong].sum() - rate[(v != flags[0]) & ~wrong].sum()), 9)
            for v in flags[1:3]
        ],
    ]


def trial(ledger, flags, y, miss):
    wrong, reported, used = read_history(ledger, flags, y, miss)
    masks = [np.ones(680, bool), reported, used, ~reported, reported & ~used]
    output = dict(
        active=int(flags[-1].sum()),
        counts=[pair(v, wrong) for v in masks],
        cells=[split(v, wrong, flags) for v in masks],
        trades=[votes(v, wrong, flags) for v in masks],
    )
    stats = []
    for focus in [reported, used]:
        counts = recent(focus)
        errors = recent(focus & wrong)
        alarm = errors >= 2
        damage = [np.flatnonzero(alarm & (choice != flags[0]) & ~wrong) for choice in flags[1:3]]
        stats.append(
            dict(
                hit=pair(alarm, wrong),
                quiet=pair(~alarm, wrong),
                on=split(alarm, wrong, flags),
                off=split(~alarm, wrong, flags),
                trades=votes(alarm, wrong, flags),
                density=[
                    [
                        int((counts == e).sum()),
                        int(((counts == e) & alarm).sum()),
                        int(((counts == e) & alarm & wrong).sum()),
                    ]
                    for e in range(9)
                ],
                first=[int(idx[0]) if len(idx) else None for idx in damage],
                blind=weighted(np.full(680, float(alarm.mean())), wrong, flags),
            )
        )
    n, k = int(reported.sum()), int(used.sum())
    chance = np.array([thin(n, k, e) for e in range(9)])[recent(reported & wrong)]
    return dict(**output, alerts=stats, uniform=weighted(chance, wrong, flags))


def summarize(rows):
    def total(values):
        return np.sum(np.asarray(values), axis=0).round(9).tolist()

    alerts = []
    for i in range(2):
        panels = [v["alerts"][i] for v in rows]
        sums = {
            key: total([p[key] for p in panels])
            for key in ("hit", "quiet", "on", "off", "trades", "density", "blind")
        }
        gains = np.array([[b - a for a, b in p["trades"][:2]] for p in panels])
        phases = [total(gains[k : k + 20]) for k in range(0, len(rows), 20)]
        alerts.append(
            dict(
                **sums,
                phases=phases,
                harmed=(gains < 0).sum(0).tolist(),
                helped=(gains > 0).sum(0).tolist(),
                first=[
                    next(
                        ([k, p["first"][m]] for k, p in enumerate(panels) if p["first"][m] is not None),
                        None,
                    )
                    for m in range(2)
                ],
            )
        )
    report = {
        key: total([v[key] for v in rows]) for key in ("active", "counts", "cells", "trades", "uniform")
    }
    a = alerts[0]
    loss, rescue = a["trades"][0]
    phases = a["phases"]
    gain = rescue - loss
    return dict(
        **report,
        alerts=alerts,
        worth_testing=gain > 0 and all(t[0] >= 0 for t in phases) and gain > a["blind"][2],
    )


def score(folder):
    meta = json.loads((folder / "receipt.json").read_bytes())
    data = {key: [] for key in KEYS}
    old = json.loads(BASE.read_bytes())
    for key, index, header, ledger, flags in blocks(folder, meta):
        p, i, move = TRIALS[index]
        fault = 8 if len(data[key]) == 81 else -1
        demand(header == [index, i, fault + 1], "order")
        y = (shifted() if move else fixture())[2][i]
        row = trial(ledger, flags, y, fault)
        if fault < 0:
            prior = old["late"][key][index]
            demand(
                prior["normal"][1:4] == [row["counts"][0][0], int(ledger[1].sum()), sum(row["counts"][2])]
                and p == prior["phase"],
                "path balance",
            )
        data[key].append(row)
    return dict(
        schema="tfcd.shared-alert.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=meta,
        rows=data,
        normal={key: summarize(values[:81]) for key, values in data.items()},
        stress={key: summarize(values[81:]) for key, values in data.items()},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    save(args.output, score(args.folder))
