"""Compare context search after successful, unsuccessful or both kinds of matched feedback."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_alert_scores import first, validate
from fault_eval import demand, save
from search_reward_eval import ARMS, BLOCK, CODE, COUNT, FIELDS, MODES, PARENT, PLAN, ROOT, check, data
from shifted_delay_scores import windows

from tfcd.artifacts import digest

COLUMNS = [
    "correct",
    "queries",
    "used",
    "held",
    "alerts",
    "switches",
    "changes",
    "low",
    "early_action",
    "early_query",
    "misses",
    "dips",
    "r1",
    "r2",
    "r3",
    "r4",
]
GROUPS = dict(known=(0, 81), missing=(81, 82), new=(82, 162), fixed=(162, 242))


def grade(table, baseline, index):
    phase, i, fault, cuts, y, target, _, _, _ = data(index)
    recovery = np.full((8, 4), -1)
    dips = np.zeros(8, int)
    if cuts:
        when, later = windows(table[:, 0], target[0], np.array([cuts]))
        recovery = when[:, 0]
        dips = later[:, 0].sum(1)
    metrics = []
    for k, (arm, row) in enumerate(zip(ARMS, table, strict=True)):
        validate(row, arm, table, y, phase, fault)
        sent, q, held, kept, _, _, _, _, _, selected, _, alarm = row
        right = sent == y
        delta = right.astype(int) - (baseline[0, 0] == y)
        delays = recovery[k]
        missed = ((delays == 0) | (delays > 42)).sum()
        values = [
            right.sum(),
            q.sum(),
            kept.sum(),
            (held == target[1]).sum(),
            alarm.sum(),
            selected.sum(),
            (sent != baseline[0, 0]).sum(),
            delta.cumsum().min(initial=0),
            first(sent != baseline[k, 0]),
            first(q != baseline[k, 1]),
            missed,
            dips[k],
            *delays,
        ]
        metrics.append(list(map(int, values)))
    return dict(phase=phase, founder=200 + i, missing=fault, cuts=cuts, values=metrics)


def summarize(x, ref, phase):
    diff = x[:, 0] - ref[:, 0]
    return dict(
        totals=x[:, [0, 1, 2, 3, 4, 5, 6, 10, 11]].sum(0).tolist(),
        by_phase=[int(diff[phase == p].sum()) if (phase == p).any() else None for p in range(4)],
        low=int(x[:, 7].min()),
        changed=int((x[:, 8] >= 0).sum()),
        rescheduled=int((x[:, 9] >= 0).sum()),
        below=int((x[:, 3] < ref[:, 3]).sum()),
        tail=int(np.where(x[:, 12:] == 0, 681, x[:, 12:]).max()),
    )


def collect(results):
    a = np.array([[r["values"] for r in results[mode]] for mode in MODES])
    phases = np.array([r["phase"] for r in results["T"]])
    panels = {}
    for key, (start, end) in GROUPS.items():
        group = a[:, start:end]
        base = group[0, :, 0]
        panels[key] = {
            mode: {arm: summarize(rows[:, k], base, phases[start:end]) for k, arm in enumerate(ARMS)}
            for mode, rows in zip(MODES, group, strict=True)
        }
    failures = np.flatnonzero(a[0, :81, 2, 0] < a[0, :81, 0, 0])
    demand(len(failures) == 6, "reference losses")
    compare = [[int(i), *map(int, a[:, i, 2, 0]), int(a[0, i, 0, 0])] for i in failures]
    repaired = all(row[2] >= row[4] for row in compare)
    checks = {}
    for group, v in panels.items():
        old, new = v["T"]["A"], v["N"]["C"]
        before, now = old["totals"], new["totals"]
        checks[group] = dict(
            net=now[0] >= before[0] + int(group in ("known", "new")),
            phases=all(g >= 0 for g in new["by_phase"] if g is not None),
            questions=now[1] <= before[1],
            low=new["low"] >= -1,
            held=new["below"] == 0,
            speed=now[-2:] == [0, 0],
        )
    return dict(
        repaired=repaired,
        known_losses=compare,
        groups=panels,
        checks=checks,
        advance=repaired and all(all(v.values()) for v in checks.values()),
    )


def score(folder, previous):
    check()
    old = json.loads((ROOT / "research/evidence/closed-alert.json").read_bytes())["tape"]
    demand(digest(previous / "routes.gz") == old["archive"], "reference archive")
    archive = folder / "routes.gz"
    header = json.loads((folder / "routes.json").read_bytes())
    h = hashlib.sha256()
    with gzip.open(previous / "routes.gz", "rb") as f:
        prev = f.read(BLOCK * 82)
    results = {}
    with gzip.open(archive, "rb") as f:
        for mode in MODES:
            blob = f.read(COUNT * BLOCK)
            demand(len(blob) == COUNT * BLOCK, "histories")
            h.update(blob)
            tables = (
                np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little")
                .reshape(COUNT, 8, 12, 680)
                .view(bool)
            )
            if mode == "T":
                demand(blob.startswith(prev), "original m7")
                original = tables
            results[mode] = [grade(t, original[i], i) for i, t in enumerate(tables)]
        demand(not f.read(1), "end")
    demand(
        header
        == dict(
            schema="tfcd.search-reward-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            archive=digest(archive),
            trace=h.hexdigest(),
            keys=list(MODES),
            arms=list(ARMS),
            fields=list(FIELDS),
        ),
        "metadata",
    )
    return dict(
        schema="tfcd.search-reward.v1", tape=header, columns=COLUMNS, rows=results, **collect(results)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "previous", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder, a.previous))
