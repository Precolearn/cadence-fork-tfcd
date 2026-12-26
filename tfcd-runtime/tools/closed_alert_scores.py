"""Disentangle the same-step vote, later state changes and the feedback sampling schedule."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_alert_eval import ARMS, BLOCK, CODE, FIELDS, KEYS, PARENT, PLAN, PRIOR, TRIALS, check_inputs
from fault_eval import demand, save
from shared_alert_scores import blocks, recent, trial
from shifted_delay_scores import windows
from single_fault_eval import mask
from switch_outage_eval import shifted

from tfcd.artifacts import digest, fixture

VALUES = (
    "correct",
    "queries",
    "used",
    "held",
    "alerts",
    "local",
    "same_local",
    "differences",
    "repairs",
    "harm",
    "low",
    "misses",
    "dips",
    "slowest",
)
STARTS = (
    "mode",
    "queried_mode",
    "admitted_mode",
    "action",
    "query",
    "write",
    "replay",
    "shared_vote",
    "local_vote",
)
PARTS = ("B-A", "D-A", "interaction", "C-A")
SLICES = ("phase0", "phase1", "phase2", "phase3", "shift", "normal", "dispute")


def first(flag):
    return int(flag.argmax()) if flag.any() else -1


def validate(row, name, all_rows, y, phase, fault):
    sent, asked, _, used, again, correct, paid, j, ring, local, active, alert = row
    received = asked & (np.arange(680) < 676) & (np.arange(680) != fault)
    wrong = sent != y
    demand(np.array_equal(received & ~wrong, correct) and not (again & ~received).any(), "receipt")
    demand(
        np.array_equal(used, received & (sent == again)) and np.array_equal(paid, used & correct),
        "eligibility",
    )
    ready = np.cumsum(np.r_[np.zeros(5, int), used])[:680] >= 2
    demand(np.array_equal(active, ready) and not ((j != ring) & ~active).any(), "cold start")
    expected = recent((used if name == "K" else received) & wrong) >= 2
    demand(np.array_equal(alert, expected), "warning time")
    choice = active & (name not in ("A", "D")) & (alert | (name == "G")) & ((name != "E") | (j != ring))
    demand(np.array_equal(local, choice) and np.array_equal(sent, np.where(local, ring, j)), "voter")
    if name in ("B", "D"):
        expect = all_rows[0 if name == "B" else 2, 1]
    else:
        bad = received & wrong
        expect = mask("delayed", phase, 0).astype(bool)
        expect[5:] |= bad[:-5]
        expect[6:] |= bad[:-6]
    demand(np.array_equal(expect, asked), "query time")
    return received


def metrics(row, base, y, target, cuts, received):
    sent, asked, held, used, again, _, _, j, ring, local, _, alert = row
    changed = sent != base[0]
    hit = sent == y
    delta = hit.astype(int) - (base[0] == y)
    delay, dips = windows(sent[None], target[0], cuts)
    values = [
        hit.sum(),
        asked.sum(),
        used.sum(),
        (held == target[1]).sum(),
        alert.sum(),
        local.sum(),
        (local & (j == ring)).sum(),
        changed.sum(),
        (delta > 0).sum(),
        (delta < 0).sum(),
        delta.cumsum().min(initial=0),
        ((delay > 42) | (delay == 0)).sum(),
        dips.sum(),
        np.where(delay == 0, 681, delay).max(),
    ]
    earliest = [
        first(m)
        for m in (
            local,
            local & received,
            local & used,
            changed,
            asked != base[1],
            used != base[3],
            again != base[4],
            j != base[7],
            ring != base[8],
        )
    ]

    return list(map(int, values)), earliest, delay.ravel().tolist()


def partition(z):
    a, b, c, d = np.asarray(z, dtype=int)[:4, :3]
    parts = [b - a, d - a, c - b - d + a, c - a]
    demand(np.array_equal(sum(parts[:3]), parts[3]), "response decomposition")
    return [p.tolist() for p in parts]


def panel(tape, key, index, saved, anchor):
    p, i, move = TRIALS[min(index, 80)]
    fault = 8 if index == 81 else -1
    _, x, labels = shifted() if move else fixture()
    y = labels[i]
    target = np.argmax(x[[i, (i + 10) % 20], :, :2], 2)
    cuts = np.array([[160, 296, 416, 560] if move else [160, 300, 420, 560]])
    base = tape[0]
    label, slot, header, ledger, flags = anchor
    demand((label, slot, header) == (key, min(index, 80), [min(index, 80), i, fault + 1]), "source order")
    demand(
        np.array_equal(base[:7], ledger) and np.array_equal(base[[7, 8, 10]], flags[[0, 1, 6]]),
        "baseline actions",
    )
    demand(trial(ledger, flags, y, fault) == saved, "previous warnings")
    static = np.where(base[11], base[8], base[0])
    stats = []
    onset = []
    times = []
    for name, row in zip(ARMS, tape, strict=True):
        received = validate(row, name, tape, y, p, fault)
        v, at, t = metrics(row, base, y, target, cuts, received)
        cause = onset[2][3] if name == "D" else at[3]
        demand(at[4] < 0 or 0 <= cause <= at[4] - 5, "query before first differing return")
        stats.append(v)
        onset.append(at)
        times.append(t)
    immediate = int((static == y).sum() - stats[0][0])
    return dict(
        phase=p,
        founder=200 + i,
        missing=fault,
        shift=move,
        static=immediate,
        values=stats,
        first=onset,
        recovery=times,
        parts=partition(stats),
        later=stats[1][0] - stats[0][0] - immediate,
    )


def summary(rows):
    data = np.array([r["values"] for r in rows])
    joint = data.sum(0)
    joint[:, 10] = data[:, :, 10].min(0)
    joint[:, 13] = data[:, :, 13].max(0)
    relative = data[:, :, :4] - data[:, 0:1, :4]
    return dict(
        n=len(rows),
        static=sum(r["static"] for r in rows),
        later=sum(r["later"] for r in rows),
        values=joint.tolist(),
        parts=partition(joint),
        better=(relative[:, :, 0] > 0).sum(0).tolist(),
        worse=(relative[:, :, 0] < 0).sum(0).tolist(),
        over=(relative[:, :, 1] > 0).sum(0).tolist(),
        lost=(relative[:, :, 3] < 0).sum(0).tolist(),
        broken=(data[:, :, 10] < -1).sum(0).tolist(),
    )


def assess(rows):
    chunks = [rows[p : p + 20] for p in range(0, 80, 20)] + [rows[80:81], rows[:81], rows[81:]]
    groups = {k: summary(sub) for k, sub in zip(SLICES, chunks, strict=True)}
    normal = groups["normal"]
    v = normal["values"][2]
    gains = [summary([r for r in rows[:81] if r["phase"] == p])["parts"][-1][0] for p in range(4)]
    checks = dict(
        net=normal["parts"][-1][0] > 0,
        phases=min(gains) >= 0,
        low=v[10] >= -1,
        queries=normal["over"][2] == 0,
        retention=normal["lost"][2] == 0,
        deadline=v[11] == 0,
        sustained=v[12] == 0,
    )
    return dict(groups=groups, phase_gains=gains, checks=checks, passed=all(checks.values()))


def score(folder, previous):
    check_inputs()
    old = json.loads(PRIOR.read_bytes())
    demand(old["tape"] == json.loads((previous / "receipt.json").read_bytes()), "reference")
    matches = blocks(previous, old["tape"])
    archive = folder / "routes.gz"
    meta = json.loads((folder / "routes.json").read_bytes())
    stamp = hashlib.sha256()
    data = {}
    with gzip.open(archive, "rb") as f:
        for key in KEYS:
            rows = []
            for index, prior in enumerate(old["rows"][key]):
                blob = f.read(BLOCK)
                demand(len(blob) == BLOCK, "short trial")
                stamp.update(blob)
                tape = (
                    np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little")
                    .reshape(8, 12, 680)
                    .view(bool)
                )
                rows.append(panel(tape, key, index, prior, next(matches)))
            demand(len(rows) == 82, "rows")
            data[key] = dict(rows=rows, **assess(rows))
            print(key, data[key]["phase_gains"], data[key]["checks"], flush=True)
        demand(not f.read(1) and next(matches, None) is None, "trailing data")
    demand(
        meta
        == dict(
            schema="tfcd.closed-alert-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            archive=digest(archive),
            trace=stamp.hexdigest(),
            keys=list(KEYS),
            arms=list(ARMS),
            fields=list(FIELDS),
        ),
        "manifest",
    )
    return dict(
        schema="tfcd.closed-alert.v1",
        protocol=PLAN,
        tape=meta,
        fields=list(VALUES),
        first=list(STARTS),
        parts=list(PARTS),
        main="m7/C",
        panels=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "previous", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    demand(not a.output.exists(), "existing")
    save(a.output, score(a.folder, a.previous))
