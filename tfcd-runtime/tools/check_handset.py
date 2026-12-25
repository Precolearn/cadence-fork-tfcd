"""Check the new phone cohort with a second parser, linear solver and native replay."""

import argparse
import csv
import io
import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import validity_inputs as inputs
from check_reference import history_neighbors, replay
from check_return import WORLDS, independent, matched, totals
from check_scope import grade
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "d16c815520f3f64f37f415925b07e8cfff9ae371eaee71938836ecb2c7f8e434"
SOURCE = "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469"


def parse(archive):
    records = []
    samples = []
    persons = []
    y = []
    with ZipFile(archive) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as inner:
        for p in range(1600, 1651):
            c = Counter(person=p, sit=0, stand=0, raw=0, tail=0, rejected=0, back=0, gap=0, runs=0)
            records.append(c)
            f = inner.read(f"wisdm-dataset/raw/phone/accel/data_{p}_accel_phone.txt").decode("ascii")
            rows = csv.reader(io.StringIO(f))
            for label, group in groupby((row for row in rows if row), lambda r: r[1]):
                if label not in ("D", "E"):
                    continue
                c["runs"] += 1
                previous = None
                window = []
                for item in group:
                    require(len(item) == 6 and int(item[0]) == p, "person")
                    t = int(item[2])
                    if previous is not None:
                        c["back"] += int(t <= previous)
                        c["gap"] += int(t - previous > 100000000)
                    previous = t
                    c["raw"] += 1
                    window.append([float(v.strip().rstrip(";")) / 9.80665 for v in item[3:]])
                    if len(window) < 50:
                        continue
                    if np.max(np.abs(window)) <= 16:
                        samples.append(window)
                        persons.append(p)
                        y.append(3 if label == "D" else 4)
                        c["sit" if label == "D" else "stand"] += 1
                    else:
                        c["rejected"] += 1
                    window = []
                c["tail"] += len(window)
    x = inputs.extract(samples)
    who = np.asarray(persons)
    use = who >= 1630
    labels = np.asarray(y)
    bank = inputs.fit(x[~use], labels[~use], x[use], labels[use], who[use])
    return bank, records


def extra(row, cell):
    s = row["scoped"]
    after = cell.setdefault("people", {}).setdefault(str(row["person"]), Counter())
    diagnostic = cell.setdefault("contrast", Counter())
    start = row["cuts"][0] if row["changes"] else 16
    require(len(row["guard"]) == 88, "guard length")
    for i, y in enumerate(row["truth"]):
        g = s["action"][i]
        match = i >= 16 and row["candidate"][i] == row["history"][i]
        if match and any(row["candidate"][j] != row["reported"][j] for j in (i - 1, i - 2, i - 3)):
            test = row["local"][i]
        else:
            test = g
        require(test == row["guard"][i], "guard used later evidence")
        if i >= 16:
            diagnostic.update(correct=test == y, rescued=test == y != g, lost=g == y != test)
        if i >= start:
            after.update(
                n=1,
                gate=g == y,
                guard=test == y,
                local=row["local"][i] == y,
                candidate=row["candidate"][i] == y,
                recent=row["recent"][i] == y,
            )


def decisions(result, cells):
    intervals = result["tests"]
    require(len(intervals) == 8, "missing comparisons")
    ok = True
    for regime, names in (
        ("fixed", ("fixed",)),
        ("permanent", ("stay", "stay_noise")),
        ("return", ("reverse", "noisy")),
    ):
        for control in ("candidate", "local", "recent"):
            if control == "recent" and regime == "fixed":
                continue
            delta = []
            for p in range(1630, 1651):
                counts = Counter()
                for name in names:
                    counts.update(cells[name]["people"][str(p)])
                delta.append((counts["gate"] - counts[control]) / counts["n"])
            ids = np.random.default_rng(25122536).integers(21, size=(10000, 21))
            bounds = np.quantile(np.asarray(delta)[ids].mean(axis=1), (0.025, 0.975))
            row = intervals[regime + "/" + control]
            np.testing.assert_allclose(
                [*row["ci95"], row["mean"]], [*bounds, np.mean(delta)], rtol=0, atol=1e-12
            )
            require(row["passed"] is bool(bounds[0] > (-0.02 if regime == "fixed" else 0)), "CI")
            ok = ok and row["passed"]
    fixed = cells["fixed"]
    rate = fixed["events"]["alarm"] / (21 * 32 * 72)
    a, b = [
        sum(cells["reverse"][k][str(i)] for i in range(1, 9)) / (21 * 32) for k in ("detect", "clear")
    ]
    require((result["false_fraction"], result["detect8"], result["clear8"]) == (rate, a, b), "alert")
    require(result["passed"] is (ok and rate <= 0.02 and a >= 0.9 and b >= 0.9), "verdict")


def verify(archive, folder):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / "handset.json").read_bytes())
    require(
        sha(archive) == SOURCE == result["source"]
        and sha(ROOT / "research/HANDSET_PROTOCOL.md") == PLAN == result["protocol"]
        and sha(ledger) == result["trace"],
        "files",
    )
    bank, quality = parse(archive)
    require(result["quality"] == quality, "source completeness")
    models, _, _ = fixture()
    groups = {"ordered": {}, "shuffled": {}}
    n = 0
    with ledger.open() as f:
        for p in range(1630, 1651):
            all_x, bits, votes = bank[p]
            for rep in range(33):

                def rng(j, p=p, rep=rep):
                    return np.random.default_rng([25122526, 3, p, rep, j])

                cells = groups["ordered" if rep == 32 else "shuffled"]
                rows = {name: json.loads(next(f)) for name in WORLDS}
                fixed = rows["fixed"]
                if rep == 32:
                    ids = []
                    left = [44, 44]
                    for j, v in enumerate(bits):
                        if left[v]:
                            ids.append(j)
                            left[v] -= 1
                    require(
                        ids == fixed["pick"]
                        and bits[ids].tolist() == fixed["truth"]
                        and votes[ids].tolist() == fixed["vote"],
                        "order",
                    )
                    source = inputs.geometry(all_x[ids], 16)
                else:
                    source = inputs.prepare(
                        dict(fixed, histories={"shared": {"vote": fixed["vote"]}}), rng(0), bank
                    )
                x = all_x[fixed["pick"]]
                closest = history_neighbors(x, 16)
                random = rng(1)
                a, b = int(random.integers(21, 35)), int(random.integers(53, 71))
                for name, y, z, cuts in independent(
                    a, b, fixed["truth"], rng(2).uniform(size=88) < 0.1, source[-1]
                ):
                    row = rows[name]
                    require(
                        (
                            row["world"],
                            row["warm"],
                            row["person"],
                            row["repeat"],
                            row["data"],
                            row["truth"],
                            row["reported"],
                            row["changes"],
                            row["cuts"],
                        )
                        == (name, 16, p, rep, "phone", y, z, cuts, [a, b]),
                        "world",
                    )
                    require(
                        (row["pick"], row["vote"]) == (fixed["pick"], fixed["vote"])
                        and len(y) == len(row["native"]) == len(row["strict"]) == 88,
                        "pair",
                    )
                    inputs.verify_votes(row, source)
                    replay(row, closest, {})
                    cell = cells.setdefault(name, {})
                    grade(row, cell, fixed)
                    totals(row, models[(p - 1630) % 20], x, cell)
                    extra(row, cell)
                    n += 1
                for i, j in (
                    ("fixed", "masked"),
                    ("reverse", "stay"),
                    ("noisy", "stay_noise"),
                    ("partial", "stay_partial"),
                ):
                    end = 88 if i == "fixed" else b + 1
                    matched(rows[i], rows[j], end)
                    require(rows[i]["guard"][:end] == rows[j]["guard"][:end], "unavailable evidence")
        require(not f.read() and result["streams"] == n == 5544 and result["ticks"] == n * 88, "coverage")
    require(result["groups"] == groups, "different counts")
    decisions(result, groups["shuffled"])
    print("Raw phone series, 5,544 trials and 487,872 native steps verified", result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    verify(args.archive, args.folder)
