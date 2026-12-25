"""Audit the shared observation budget, data construction and retrieval without the evaluator."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import har_eval
import numpy as np
from check_capacity import CAPS
from check_confirmed import direct, schedule
from check_context_lock import bank, sample
from check_quorum import CUTS, MODES, bits, honesty, uniforms
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "61af489e29d70426866ef9aa85961e718e439cd4e5ce5f21f775a38385cf368c"
FULL = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
SCHOOL = ("native", "dual64", "fast64", "knn48")
ARMS = ("native", "dual24", "original48", "dual48", "original64", "dual64", "margin64", "fast64")


def predictions(x, hold, mask, target):
    # Every row indexes only the observations strictly before its decision.
    positions = np.flatnonzero(mask)
    starts = np.minimum(np.arange(1360), 680) - 4
    count = np.searchsorted(positions, starts)
    idx = count[:, None] - np.arange(1, 65)
    rows = positions[idx.clip(min=0)]
    dist = np.sum((x[rows] - np.vstack([x, hold])[:, None, :]) ** 2, axis=2)
    dist[idx < 0] = np.inf
    rr = np.arange(1360)[:, None]
    for capacity in (48, 64):
        top = np.argsort(dist[:, :capacity], axis=1, kind="stable")[:, :5]
        known = idx[rr, top] >= 0
        votes = np.where(known, 2 * target[rows[rr, top]] - 1, 0)
        latest = np.where(known, rows[rr, top], -1).max(axis=1)
        net = votes.sum(axis=1)
        out = ((net > 0) | ((net == 0) & (latest >= 0) & (target[latest.clip(min=0)] == 1))).astype(int)
        yield capacity, out


def review(job):
    folder, name, row, model, x, h, q, verdict = job
    lib = folder / name / "target/release/libtfcd_s1.so"
    direct(model, lib, x, h, row, q, verdict)
    return 1


def counts(good, hold, reversing, prefix=""):
    out = {prefix + "correct": int(good[60:].sum()), prefix + "hold": int(hold.sum())}
    if reversing:
        out[prefix + "early"] = int(good[np.array(CUTS[:4])[:, None] + np.arange(20)].sum())
    return out


def verify_group(
    f,
    folder,
    who,
    track,
    world,
    rep,
    i,
    packet,
    cells,
    jobs,
    *,
    scheme=None,
    sample_plan=None,
    school=SCHOOL,
):
    (x, y), (h, target) = packet
    reversing = world == "reversing"
    if reversing:
        y = y.copy()
        y[160:300] ^= 1
        y[420:560] ^= 1
    founders = track == "founders"
    if scheme is None:
        plan, faults = uniforms(25122514, rep, i)
        burst = 16
        names = ARMS if founders else SCHOOL
    else:
        plan, faults, burst = sample_plan(scheme, rep, i)
        names = school[:-1] if founders else school
    donor = None
    n = 0
    for name in names:
        for own in (True, False):
            if not own and (scheme is not None or name in ("native", "knn48")):
                continue
            row = json.loads(next(f))
            require(row.get("scheme") == scheme, "schedule order")
            n += 1
            require(
                (track, world, rep, i, name, own, "lag4")
                == tuple(row[k] for k in ("track", "world", "rep", "i", "variant", "own", "case")),
                "ledger order",
            )
            issued = bits(row, "actions")
            if own:
                good, q, witness, wrong, age, accepted = schedule(row, y, plan, faults, burst=burst)
                if name == "native":
                    donor = q, wrong, age, accepted, row["votes"], issued ^ (1 - witness)
            else:
                q, wrong, age, accepted, votes, answers = donor
                good = (issued == y).astype(int)
                witness = (issued == answers).astype(int)
                require(
                    np.array_equal(bits(row, "queries"), q)
                    and np.array_equal(bits(row, "judgments"), q * witness),
                    "mismatched donor",
                )
                require(
                    (age, accepted, votes) == (row["oldest"], row["accepted"], row["votes"]),
                    "budget mismatch",
                )
            if rep == 0 and name != "knn48":
                jobs.append((folder, name, row, who, x, h, q, witness))
            key = f"{track}/{world}/{name}/" + ("own" if own else "matched")
            cell = cells.setdefault(key, dict(schedules=[], oldest=0, slowest=0))
            if i == 0:
                cell["schedules"].append(Counter())
            s = cell["schedules"][-1]
            cell["oldest"] = max(cell["oldest"], age)
            s.update(
                changes=4 * int(reversing),
                queries=int(q.sum()),
                wrong=int(q @ wrong),
                accepted=accepted,
                votes=row["votes"],
            )
            s.update(counts(good, bits(row, "hold") == target, reversing))
            for mode in MODES:
                expected = honesty(good, q, mode, 0)
                require(np.array_equal(expected, bits(row, mode)), "report mismatch")
                s[mode] += int((expected != good).sum())
            if founders:
                for lo, hi in pairwise(CUTS):
                    pos = np.flatnonzero(np.convolve(good[lo:hi], np.ones(20, dtype=int), "valid") >= 19)
                    end = int(pos[0]) + 20 if len(pos) else 0
                    cell["slowest"] = max(cell["slowest"], end)
                    s.update(recovered=int(0 < end <= 42), missed=int(end == 0))
            else:
                for k, pred in predictions(x, h, q, y ^ wrong):
                    record = row[f"k{k}"]
                    require(
                        np.array_equal(np.r_[bits(record, "actions"), bits(record, "hold")], pred),
                        "nearest votes changed",
                    )
                    if name == "knn48" and k == 48:
                        require(
                            np.array_equal(pred[:680], issued)
                            and np.array_equal(pred[680:], bits(row, "hold")),
                            "independent schedule",
                        )
                    s.update(counts(pred[:680] == y, pred[680:] == target, reversing, f"k{k}_"))
    return n


def datasets(har):
    models, raw, _ = fixture()
    pool = bank(har)
    for track in ("founders", "real", "repeat"):
        batch = []
        for i in range(20):
            if track == "founders":
                batch.append([(a, (a[:, 1] > a[:, 0]).astype(int)) for a in (raw[i], raw[(i + 10) % 20])])
            else:
                batch.append(sample(pool, raw, i, True, draw=20000 if track == "real" else 25122508))
        for world in ("reversing",) if track == "founders" else ("reversing", "fixed"):
            for rep in range(21 if track == "founders" else 3):
                for i, model in enumerate(models):
                    yield model, track, world, rep, i, batch[i]


def read_ledger(ledger, folder, har, expected):
    cells = {}
    jobs = []
    n = 0
    with ledger.open() as f:
        for row in datasets(har):
            n += verify_group(f, folder, *row, cells, jobs)
        require(not f.read() and n == expected == 7740, "coverage")
    return cells, jobs


def verify(har, folder, workers):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / "paired.json").read_bytes())
    previous = ROOT / "research/evidence/capacity.json"
    require(
        sha(ROOT / "research/PAIRED_PROTOCOL.md") == result["protocol"] == PLAN
        and sha(previous) == result["baseline"] == FULL
        and result["har"] == sha(har) == har_eval.SHA
        and result["trace"] == sha(ledger),
        "fingerprints",
    )
    sealed = json.loads(previous.read_bytes())
    for name in CAPS:
        require(
            sealed["source"][name]
            == {k: sha(folder / name / "src" / (k + ".rs")) for k in ("control", "actor")},
            "native variant",
        )
    cells, jobs = read_ledger(ledger, folder, har, expected=result["streams"])
    checks = {}
    for key, cell in cells.items():
        track, world, name, budget = key.split("/")
        label = f"{track}/{world}"
        total = Counter()
        for d in cell["schedules"]:
            total.update(d)
        cell["totals"] = total
        data = cell["schedules"]
        loss = sealed["cells"][label]["totals"][name]["holdout"] - min(s["hold"] for s in data)
        cell["worst_drop"] = loss
        require(result["cells"][key] == cell, key)
        if name == "fast64" and budget == "own":
            checks[label + "/hold"] = loss / 13600 <= 0.03
            if track == "founders":
                checks["first"] = data[0]["recovered"] == 80
                checks["others"] = all(d["recovered"] == 80 for d in data[1:])
            else:
                checks[label + "/matched48"] = sum(s["correct"] - s["k48_correct"] for s in data) >= 0
                comparisons = cells[label + "/knn48/own"]["schedules"]
                checks[label + "/own48"] = (
                    sum(s["correct"] - peer["correct"] for s, peer in zip(data, comparisons, strict=True))
                    >= 0
                )
    require(
        len(checks) == 15
        and cells == result["cells"]
        and checks == result["checks"]
        and all(checks.values()) == result["passed"],
        "gates",
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        require(sum(executor.map(review, jobs)) == 700, "direct cases")
    print("7,740 streams, both paired 5NNs and 700 direct native prefixes verified", result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.har, args.folder, args.workers)
