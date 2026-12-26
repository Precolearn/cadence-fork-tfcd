"""Reconstruct the three histories, verify every clock, and replay C and rotating controls."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_closed_alert import FLAGS, ORDER, actor_sources, controls, recover, verify_votes
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture

LABELS = [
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


def altered(key):
    a, c = actor_sources("m7")
    cond = "if crosses && (self.fast >= 1.01 || self.slow < 0.03) {"
    require(a.count(cond) == 1 and key in ("T", "N", "P"), "search site")
    if key != "T":
        bit = "true" if key == "P" else "false"
        a = a.replace(cond, cond[:-2] + " && (reward == " + bit + ") {")
    return a, c


def config(idx):
    if idx in (80, 81):
        return 1, 17, [160, 296, 416, 560], 8 if idx == 81 else -1
    u = idx if idx < 80 else idx - 82 if idx < 162 else idx - 162
    p, i = divmod(u, 20)
    cuts = [160, 300, 420, 560]
    if idx >= 162:
        cuts = []
    elif idx >= 82:
        u = 11 * i + 5 * p
        cuts = [168 + u % 17, 308 + (u + 7) % 17, 428 + (u + 14) % 17, 568 + (u + 21) % 17]
    return p, i, cuts, -1


def unpack(blob):
    data = np.frombuffer(blob, "u1").reshape(8, 12, 85)
    return np.unpackbits(data[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)


def different(one, two):
    points = np.flatnonzero(one != two)
    return int(points[0]) if points.size else -1


def inspect(lib, idx, blob, original):
    p, i, cuts, drop = config(idx)
    models, x, _ = fixture()
    z = x[i]
    held = x[(i + 10) % 20]
    target = held[:, 1] > held[:, 0]
    y = z[:, 1] > z[:, 0]
    for start in cuts:
        y[start:] = ~y[start:]
    other = unpack(original)
    current = unpack(blob)
    ref = other[0, 0]
    values = []
    writes = 0
    for k, arm in enumerate(ORDER):
        row = current[k]
        arrived = controls(row, arm, p, drop, y, current)
        sent, asked, hold, used, _, _, _, _, _, local, _, alarm = row
        if arm == "C" or k == [0, 1, 3, 4, 5, 6, 7][idx % 7]:
            writes += verify_votes(lib, models[i], z, held, row, arm, arrived)
        steps, dips = recover(sent, y, cuts) if cuts else ([-1] * 4, 0)
        delta = np.where(sent == ref, 0, np.where(sent == y, 1, -1))
        values.append(
            [
                int(t)
                for t in [
                    (sent == y).sum(),
                    asked.sum(),
                    used.sum(),
                    (hold == target).sum(),
                    alarm.sum(),
                    local.sum(),
                    np.count_nonzero(delta),
                    min(0, np.cumsum(delta).min()),
                    different(sent, other[k, 0]),
                    different(asked, other[k, 1]),
                    sum(t == 0 or t > 42 for t in steps),
                    dips,
                    *steps,
                ]
            ]
        )
    return dict(phase=p, founder=i + 200, missing=drop, cuts=cuts, values=values), writes


def totals(base, items, k):
    rows = [t["values"][k] for t in items]
    gains = [[] for _ in range(4)]
    loss = 0
    for b, r, row in zip(base, items, rows, strict=True):
        back = b["values"][0]
        gains[r["phase"]].append(row[0] - back[0])
        loss += int(row[3] < back[3])
    tail = max(d if d else 681 for r in rows for d in r[12:])
    return dict(
        totals=[sum(s[j] for s in rows) for j in [0, 1, 2, 3, 4, 5, 6, 10, 11]],
        by_phase=[sum(g) if g else None for g in gains],
        low=min(r[7] for r in rows),
        changed=sum(r[8] != -1 for r in rows),
        rescheduled=sum(r[9] != -1 for r in rows),
        below=loss,
        tail=tail,
    )


def combine(tapes):
    failures = []
    t = tapes["T"]
    for i in range(81):
        before = t[i]["values"][0][0]
        answers = [v[i]["values"][2][0] for v in tapes.values()]
        if answers[0] < before:
            failures.append([i, *answers, before])
    require(len(failures) == 6, "failures")
    repaired = not any(r[2] < r[-1] for r in failures)
    checks = {}
    groups = {}
    for name, indices in (
        ("known", slice(81)),
        ("missing", slice(81, 82)),
        ("new", slice(82, 162)),
        ("fixed", slice(162, None)),
    ):
        groups[name] = {
            k: {arm: totals(t[indices], items[indices], j) for j, arm in enumerate(ORDER)}
            for k, items in tapes.items()
        }
        a = groups[name]["T"]["A"]
        b = groups[name]["N"]["C"]
        margin = b["totals"][0] - a["totals"][0]
        checks[name] = dict(
            net=margin > 0 if name in ["known", "new"] else margin >= 0,
            phases=not any(v is not None and v < 0 for v in b["by_phase"]),
            questions=a["totals"][1] >= b["totals"][1],
            low=b["low"] >= -1,
            held=not b["below"],
            speed=sum(b["totals"][-2:]) == 0,
        )
    return dict(
        repaired=repaired,
        known_losses=failures,
        checks=checks,
        groups=groups,
        advance=all(value for test in checks.values() for value in test.values()) and repaired,
    )


def verify(folder, previous, saved, workers):
    require(1 <= workers <= 8, "workers")
    arch = folder / "routes.gz"
    prior = previous / "routes.gz"
    prev = ROOT / "research/evidence/closed-alert.json"
    require(sha(prior) == json.loads(prev.read_bytes())["tape"]["archive"], "prior")
    history = {}
    source = []
    stamp = hashlib.sha256()
    committed = 0
    with (
        gzip.open(prior, "rb") as old,
        gzip.open(arch, "rb") as f,
        TemporaryDirectory() as tmp,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for mode in ["T", "N", "P"]:
            lib = build(Path(tmp) / mode, *altered(mode))
            jobs = []
            for i in range(242):
                b = f.read(8160)
                stamp.update(b)
                if mode == "T":
                    if i < 82:
                        require(b == old.read(8160), "known history")
                    source.append(b)
                jobs.append(pool.submit(inspect, lib, i, b, source[i]))
            history[mode] = []
            for i, job in enumerate(jobs, 1):
                row, n = job.result()
                committed += n
                history[mode].append(row)
                if i % 40 == 0 or i == 242:
                    print(mode, i, committed, flush=True)
        require(not f.read(1), "trailing data")
    meta = dict(
        schema="tfcd.search-reward-raw.v1",
        protocol=sha(ROOT / "research/SEARCH_REWARD_PROTOCOL.md"),
        driver=sha(ROOT / "tools/closed_alert.c"),
        parent=sha(prev),
        archive=sha(arch),
        trace=stamp.hexdigest(),
        keys=["T", "N", "P"],
        arms=list(ORDER),
        fields=FLAGS,
    )
    result = dict(
        schema="tfcd.search-reward.v1", tape=meta, columns=LABELS, rows=history, **combine(history)
    )
    require(
        json.loads((folder / "routes.json").read_bytes()) == meta
        and json.loads(saved.read_bytes()) == result,
        "totals and individual histories",
    )
    print("Checked 5,808 histories and replayed 1,452 including all C,", committed, "commits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "saved"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
