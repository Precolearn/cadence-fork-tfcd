"""Measure equal-action voter effects by one-site removal and one-site addition."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_alert_scores import first
from closed_alert_scores import validate as validate_clock
from fault_eval import demand, save
from mode_site_eval import (
    ARMS,
    CHANNELS,
    CODE,
    PARENT,
    PLAN,
    PRIOR,
    TRIALS,
    WIDTH,
    decode,
    sites,
    validate,
)
from switch_outage_eval import shifted

from tfcd.artifacts import digest, fixture

COLS = ["score", "queries", "accepted", "hold", "floor_E"]
FIELDS_BY_ROLE = {"issued": 0, "schedule": 1, "admission": 3, "retention": 2, "J": 7, "L": 8}
COMPARE = list(FIELDS_BY_ROLE.values())
DELTA = list(FIELDS_BY_ROLE)
EFFECT = [
    "j",
    "score_change",
    "first_action",
    "first_admission",
    "hold_changes",
    "same_replay",
    "matches_other",
    "unchanged",
]


def identical(a, b):
    return np.array_equal(a[COMPARE], b[COMPARE])


def onset(a, b):
    return [first(a[i] != b[i]) for i in COMPARE]


def check_mode(row, policy, j, truth, phase):
    sent, asked, _, _, again, _, _, mixed, ring, issued, active, alarm, rj, rl, record = row
    changed = row[:12].copy()
    both = active & alarm & (mixed == ring)
    if j >= 0:
        demand(policy in "CE" and j < 676 and both[j] and asked[j], "site")
        changed[9, j] ^= True
    arrived = validate_clock(changed, "C" if policy == "C" else "E", None, truth, phase, -1)
    choice = issued.copy()
    if policy in "RS":
        choice[both] = (rj[both] != rl[both]) == (policy == "R")
    demand(np.array_equal(choice & arrived, record) and not ((rj | rl) & ~arrived).any(), "delivery mode")
    demand(np.array_equal(np.where(record, rl, rj), again), "delivery action")
    demand(not (both & (sent != mixed)).any(), "equal action")


def effect(base, other, row, j, truth):
    demand(
        np.array_equal(row[[0, 1, 7, 8], : j + 5], base[[0, 1, 7, 8], : j + 5])
        and np.array_equal(row[3:7, :j], base[3:7, :j])
        and np.array_equal(row[12:14, : j + 1], base[12:14, : j + 1]),
        "before receipt",
    )
    a, b = int((row[0] == truth).sum()), int((base[0] == truth).sum())
    return [
        int(j),
        a - b,
        first(row[0] != base[0]),
        first(row[3] != base[3]),
        int((row[2] != base[2]).sum()),
        int(row[12, j] == row[13, j]),
        int(identical(row, other)),
        int(identical(row, base)),
    ]


def trial(index, rows, original):
    phase, i, move = TRIALS[index]
    _, x, y = shifted() if move else fixture()
    truth = y[i]
    held = np.argmax(x[(i + 10) % 20, :, :2], 1)
    demand(np.array_equal(rows[:2, :12], original[[2, 4]]), "C and E")
    metrics = []
    for name, row in zip(ARMS, rows[:4], strict=True):
        check_mode(row, name, -1, truth, phase)
        hit = row[0] == truth
        floor = (hit.astype(int) - (rows[1, 0] == truth)).cumsum().min(initial=0)
        metrics.append(
            list(map(int, [hit.sum(), row[1].sum(), row[3].sum(), (row[2] == held).sum(), floor]))
        )
    start = 4
    changes = []
    two = []
    for side, policy in enumerate("CE"):
        altered = []
        for j in sites(rows[side]):
            row = rows[start]
            check_mode(row, policy, int(j), truth, phase)
            altered.append(effect(rows[side], rows[1 - side], row, j, truth))
            start += 1
        two.append({r[0] for r in altered if r[6] and not r[7]})
        changes.append(altered)
    demand(start == len(rows), "unused sites")
    c, e, r, s = rows[:4]
    stats = np.asarray(metrics)[:, :4]
    contrast = np.stack(
        [
            stats[2] - stats[1],
            stats[3] - stats[1],
            stats[0] - stats[2] - stats[3] + stats[1],
            stats[0] - stats[1],
        ]
    )
    demand(np.array_equal(contrast[:3].sum(0), contrast[-1]), "partition")
    return dict(
        phase=phase,
        founder=i + 200,
        shift=bool(move),
        values=metrics,
        first=[onset(row, e) for row in rows[:4]],
        effects=changes,
        paired=sorted(two[0] & two[1]),
        parts=contrast.tolist(),
        same=[identical(c, e), identical(r, c), identical(s, e), identical(s, c), identical(r, e)],
    )


def aggregate(rows):
    stats = np.asarray([r["values"] for r in rows])
    total = stats.sum(0)
    total[:, 4] = stats[:, :, 4].min(0)
    eq = np.array([r["same"] for r in rows])
    counts = []
    for side in (0, 1):
        block = np.array([v for r in rows for v in r["effects"][side]])
        counts.append(
            [
                len(block),
                int((block[:, 2] >= 0).sum()),
                int((block[:, 3] >= 0).sum()),
                int((block[:, 4] > 0).sum()),
                int(block[:, 7].sum()),
                int(((block[:, 2] >= 0) & (block[:, 5] == 1)).sum()),
            ]
        )
    return dict(
        totals=total.tolist(),
        parts=np.asarray([r["parts"] for r in rows]).sum(0).tolist(),
        same=eq.sum(0).tolist(),
        replay_only=bool(eq[:, 1:3].all()),
        store_only=bool(eq[:, 3:].all()),
        counts=counts,
        paired=sum(bool(r["paired"]) for r in rows),
    )


def score(folder, reference):
    validate()
    meta = json.loads((folder / "sites.json").read_bytes())
    archive = folder / "sites.gz"
    prior = reference / "routes.gz"
    demand(digest(prior) == json.loads(PRIOR.read_bytes())["tape"]["archive"], "prior")
    trace = hashlib.sha256()
    trials = []
    with gzip.open(archive, "rb") as f, gzip.open(prior, "rb") as g:
        for index, n in enumerate(meta["groups"]):
            demand(4 <= n <= 1356 and index < 81, "size")
            raw = f.read(n * WIDTH)
            demand(len(raw) == n * WIDTH, "short group")
            trace.update(raw)
            old = np.unpackbits(np.frombuffer(g.read(8160), "u1"), bitorder="little").reshape(8, 12, 680)
            trials.append(trial(index, decode(raw), old))
        demand(len(trials) == 81 and not f.read(1), "coverage")
    demand(
        meta
        == dict(
            schema="tfcd.mode-site-inputs.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=CODE,
            order=list(ARMS),
            channels=list(CHANNELS),
            groups=meta["groups"],
            archive=digest(archive),
            trace=trace.hexdigest(),
        ),
        "manifest",
    )
    result = aggregate(trials)
    print(result)
    return dict(
        schema="tfcd.mode-site.v1",
        protocol=PLAN,
        tape=meta,
        fields=COLS,
        first=DELTA,
        effect=EFFECT,
        parts=["R-E", "S-E", "interaction", "C-E"],
        same=["CE", "RC", "SE", "SC", "RE"],
        counts=["sites", "action", "admitted", "hold", "unchanged", "action_after_equal"],
        summary=result,
        rows=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "reference", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    save(a.out, score(a.folder, a.reference))
