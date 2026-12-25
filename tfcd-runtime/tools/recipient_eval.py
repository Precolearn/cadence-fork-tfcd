"""Study only decisions in which a pooled confirmation would change the local answer."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from choice_transfer_eval import batches
from confirmation_repeat_eval import neighbors, predict
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from recent_confirmation_eval import uses
from switch_direction_eval import CASES, sequences

from tfcd.artifacts import digest, fixture, write

PLAN = "5c7c7d258414238532c861372eda6260cb1011b084dc821f7b0c111569d7ebf1"
PARENT = "24efc06471cf5a2729bcbb9004453cab99e3e5a1057ac629ed088eae91d8dd47"
ARMS = ("native", "dual64")
STAGES = ("known", "fresh")
WINDOWS = (*CASES, "aligned", "away")
METHODS = ("CH", "direction", "robust", "actor", "donor", "local48", "seen", "personal")
COLUMNS = [
    "arm",
    "side",
    "rep",
    "model",
    "initial",
    "world",
    "phase",
    "high",
    "low",
    "owner",
    "y",
    "a",
    "h",
    "c",
    "m",
    "k",
    "seen",
    "personal8",
    "direction8",
]


def opportunities(out, shown, owners, knn, mask, initial):
    """Return decisions and previous evidence, excluding the current settlement."""
    h, c = out[:, 5:7].T
    take = np.flatnonzero(uses(out, shown)[0][:, 0] & mask[:, 0] & (c != h))
    demand(not take.size or take.min() >= 10, "incomplete history")
    back = take[:, None] - np.arange(1, 9)
    delta = (c[back] == shown[back]).astype(int) - (h[back] == shown[back])
    same = owners[back] == owners[take, None]
    direction = (c[back] == c[take, None]) & (h[back] == h[take, None])
    around = mask[take, 2 - initial].astype(int) + 2 * mask[take, initial + 1]
    demand(np.all(around <= 2), "overlapping cuts")
    return np.column_stack(
        [
            around,
            take // 256,
            take % 256,
            owners[take],
            out[take, 4:8],
            knn[take],
            same.sum(1),
            8 + (same * delta).sum(1),
            8 + (direction * delta).sum(1),
        ]
    ).astype("u1")


def extract(har, folder, repetitions=range(9, 57), *, origin=0, loader=banks):
    """Offset only the stored byte. Sampling, cuts and group membership use the original draw."""
    demand(
        origin >= 0 and origin % 24 == 0 and all(9 <= rep - origin <= 255 for rep in repetitions),
        "draw encoding",
    )
    models = fixture()[0]
    data = loader(har)
    layouts = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    tape = bytearray()
    trace = hashlib.sha256()
    n = 0
    for kind, name in enumerate(ARMS):
        lib = compile_variant(folder, name)
        demand(
            {k: digest(folder / name / "src" / (k + ".rs")) for k in ("actor", "control")}
            == layouts[name],
            "layout",
        )
        for side in range(2):
            train, hold = data[side], data[1 - side]
            a, b, _, _ = hard_eval.zscore(train[0], hold[0])
            groups = ((a, *train[1:]), (b, *hold[1:]))
            for rep, i, r, worlds, z, mask, sign in sequences(lib, models, data, side, repetitions):
                _, (x, actual, p) = batches(groups, rep, i, side)
                demand(np.array_equal(actual, z), "receiver")
                ids = neighbors(x, 48)
                trace.update(bytes.fromhex(sign))
                for g, key in enumerate(CASES):
                    out, truth, shown = worlds[key]
                    knn = predict(ids, shown)
                    trace.update(knn.astype("u1").tobytes())
                    for row in opportunities(out, shown, p, knn, mask, r):
                        t = 256 * int(row[1]) + int(row[2])
                        tape.extend((kind, side, rep - origin, i, r, g, *row[:4], truth[t], *row[4:]))
                    n += 1
                if (rep - 8) % 6 == 0 and i == 19 and r:
                    print(name, side, rep, n, "streams", flush=True)
    demand(n == 640 * len(repetitions), "path count")
    return bytes(tape), trace.hexdigest()


def stack(rows):
    ch = np.ones(len(rows), bool)
    c = rows[:, 13]
    return np.column_stack(
        [
            ch,
            rows[:, 18] > 8,
            rows[:, 18] >= 11,
            rows[:, 11] == c,
            rows[:, 14] == c,
            rows[:, 15] == c,
            rows[:, 16] > 0,
            rows[:, 17] > 8,
        ]
    )


def cube(indices, values, shape):
    total = np.zeros((*shape, values.shape[1]), dtype=np.int64)
    np.add.at(total, indices, values)
    return total


def window(rows):
    _, side, rep, _, initial, _, phase, _, _, person, y, _, _, c, *_ = rows.T
    block = side * 16 + initial * 8 + (rep - 9) % 24 // 3
    gain = np.where(c == y, 1, -1)
    active = stack(rows)
    selected = gain[:, None] * active
    counts = cube((block, person, phase), active.astype(int), (32, 31, 3))
    scores = cube((block, person, phase), selected, (32, 31, 3))
    cells = scores.sum(axis=(1, 2))
    persons = scores.sum(axis=(0, 2))[1:]
    totals = counts.sum(axis=(0, 1, 2))
    diff = cells.sum(axis=0)
    n = counts[..., 0].ravel()
    full = scores[..., 0].ravel()
    wanted = counts.reshape(-1, len(METHODS))
    random = [
        sum((Fraction(int(full[i] * wanted[i, j]), int(n[i])) for i in np.flatnonzero(n)), Fraction())
        for j in range(len(METHODS))
    ]
    values = [
        [int(k), int(d), round(1000 * (int(d) - r))] for k, d, r in zip(totals, diff, random, strict=True)
    ]
    demand(np.array_equal(persons.sum(0), diff) and values[0][2] == 0, "unbalanced")
    return (
        dict(methods=values, people=persons.tolist(), by_cell=cells.tolist(), strata=split(rows, gain)),
        counts[..., 0].sum(2),
        scores[..., 0].sum(2),
    )


def split(rows, gain):
    who = rows[:, 9]
    seen = np.minimum(rows[:, 16], 2)
    direction = np.searchsorted([8, 9, 11], rows[:, 18], side="right")
    result = {}
    for label, keep in (("all", who > 0), ("16", who == 16)):
        result[label] = cube(
            (seen[keep], direction[keep]), np.column_stack([np.ones(len(rows), int), gain])[keep], (3, 4)
        ).tolist()
    return result


def reconcile(parent, name, key, counts, scores):
    for side in range(2):
        for r in range(2):
            old = parent["cells"][f"{name}/{side}"][str(r)]
            section = slice(side * 16 + r * 8, side * 16 + r * 8 + 8)
            n, d = counts[section], scores[section]
            for j, batch in enumerate(old["batches"]):
                row = batch["worlds"][key]
                demand(n[j].sum() == row[14] + row[15] and d[j].sum() == row[15] - row[14], "old batch")
            for person, row in old["people"][key].items():
                p = int(person)
                demand(
                    n[:, p].sum() == row[14] + row[15] and d[:, p].sum() == row[15] - row[14],
                    "old person",
                )


def result(data, parent):
    rows = np.frombuffer(data, "u1").reshape(-1, len(COLUMNS))
    demand(np.all(rows[:, 12] != rows[:, 13]), "irrelevant ties")
    report = {}
    for arm, name in enumerate(ARMS):
        for episode, stage in enumerate(STAGES):
            subset = rows[(rows[:, 0] == arm) & ((rows[:, 2] >= 33) == episode)]
            stats = {}
            for g, key in enumerate(WINDOWS):
                take = subset[:, 5] == min(g, 3)
                if g >= 4:
                    take &= subset[:, 6] == g - 3
                view, counts, scores = window(subset[take])
                if stage == "known":
                    reconcile(parent, name, key, counts, scores)
                stats[key] = view
            totals = np.stack([v["by_cell"] for v in stats.values()])
            passed = (totals[:4].min(axis=0) >= 0) & (totals[4] > 0)
            ret = stats["return"]
            ok = bool(
                passed[:, 1].all()
                and ret["methods"][1][1] >= ret["methods"][0][1]
                and ret["methods"][1][2] > 0
                and min(row[1] for row in ret["people"]) >= 0
            )
            report[name + "/" + stage] = dict(windows=stats, passed=passed.sum(0).tolist(), primary=ok)
    return report


def compute(har, folder):
    source = ROOT / "research/evidence/confirmation-repeat.json"
    demand(
        digest(source) == PARENT and digest(ROOT / "research/RECIPIENT_PROTOCOL.md") == PLAN,
        "frozen inputs",
    )
    parent = json.loads(source.read_bytes())
    demand(digest(har) == parent["har"], "HAR source")
    folder.mkdir(exist_ok=False)
    tape, trace = extract(har, folder)
    views = result(tape, parent)
    with (
        (folder / "opportunities.bin.gz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z,
    ):
        z.write(tape)
    return dict(
        schema="tfcd.recipient.v1",
        protocol=PLAN,
        parent=PARENT,
        har=parent["har"],
        methods=list(METHODS),
        columns=COLUMNS,
        totals=["used", "gain", "above_random_milli"],
        streams=30720,
        ticks=20889600,
        events=len(tape) // len(COLUMNS),
        disputes=hashlib.sha256(tape).hexdigest(),
        trace=trace,
        views=views,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    write(args.folder / "recipient.json", compute(args.har, args.folder))
