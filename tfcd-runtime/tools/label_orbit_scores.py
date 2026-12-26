"""Compare the genuine arrangement with its complete within-person finite reference."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from cohort_alarm_scores import population
from fault_eval import demand, save
from label_orbit_eval import (
    COUNT,
    DRIVER,
    LINK,
    PARENT,
    PLAN,
    PROTOCOL,
    SHELLS,
    SIZE,
    SOURCE,
    assignments,
)
from rotating_source_draw import panel, sample, seating

from tfcd.artifacts import digest

FIELDS = [
    "trials",
    "eligible",
    "floor_people",
    "gain",
    "true_minus",
    "wins",
    "ties",
    "losses",
    "both",
    "only_true",
    "only_other",
    "neither",
]
WORLDS = ("fixed", "all")


def compare(matrix, radius, reference):
    active = matrix[:, 0]
    people = matrix[:, 1:10]
    lows = matrix[:, 10:]
    demand(
        matrix.shape == (COUNT, 19)
        and 0 <= active.min() <= active.max() <= 1
        and -1 <= lows.min() <= lows.max() <= 0
        and abs(people.astype(int)).max() <= 67,
        "range",
    )
    demand(not people[active == 0].any(), "disabled offer")
    original = int(np.flatnonzero(radius == 0)[0])
    gain = people.sum(1)
    true = gain[original]
    chosen = active[original]
    demand(
        (int(true), int(chosen), int(-lows[original].min()))
        == (reference[0], reference[-1], reference[3]),
        "pair",
    )
    difference = true - gain
    table = np.column_stack(
        [
            np.ones(COUNT, int),
            active,
            -lows.sum(1),
            gain,
            difference,
            difference > 0,
            difference == 0,
            difference < 0,
            active * chosen,
            (1 - active) * chosen,
            active * (1 - chosen),
            (1 - active) * (1 - chosen),
        ]
    )
    total = table.sum(0)
    demand(
        total[3] + total[4] == COUNT * true and sum(total[5:8]) == sum(total[8:]) == COUNT, "accounting"
    )
    sums = np.zeros((10, len(FIELDS)), dtype=np.int64)
    np.add.at(sums, radius, table)
    demand(tuple(sums[:, 0]) == SHELLS and sums[0, 4] == 0, "radius")
    return dict(
        index=original,
        truth=matrix[original].tolist(),
        low=int(gain.min()),
        high=int(gain.max()),
        total=total.tolist(),
    ), sums


def summary(batches):
    result = {}
    passed = True
    for w, array in zip(WORLDS, batches, strict=True):
        rows = []
        for group in array:
            source = {k: v.tolist() for k, v in zip("UDE", group, strict=True)}
            u, d, e = group.sum(1)[:, 4].tolist()
            joint = d + e
            extra = joint - 2 * u
            passed = passed and joint > 0 and extra > 0
            rows.append(dict(source=source, numerator=[u, d, e, joint, extra]))
        result[w] = rows
    return result, passed


def score(folder, har):
    demand(digest(PROTOCOL) == PLAN and digest(SOURCE) == DRIVER and digest(LINK) == PARENT, "scope")
    parent = json.loads(LINK.read_bytes())
    demand(digest(har) == parent["har"], "input")
    train, test = population(har)
    data = [np.concatenate(z) for z in zip(train, test, strict=True)]
    roles = panel(seating(train[2], test[2]))[0]
    tape = json.loads((folder / "labels.json").read_bytes())
    archive = folder / "counts.gz"
    trace = hashlib.sha256()
    batches = np.zeros((2, 3, 3, 10, len(FIELDS)), dtype=np.int64)
    cases = {}
    with gzip.open(archive, "rb") as src:
        for i, alloc in enumerate(roles):
            for j in range(9):
                _, offers, _ = sample(data, alloc, i, j)
                for k, key in enumerate("UDE"):
                    v, p = [a[offers[key]] for a in data[1:]]
                    _, radius = assignments(v, p)
                    for side, w in enumerate(WORLDS):
                        raw = src.read(COUNT * SIZE)
                        demand(len(raw) == COUNT * SIZE, "short read")
                        trace.update(raw)
                        block = np.frombuffer(raw, "i1").reshape(COUNT, SIZE)
                        prev = parent["cells"][f"{w}/{i}"]["rows"][j]["arms"][key + "/RP"]
                        row, counts = compare(block, radius, prev)
                        batches[side, i // 10, k] += counts
                        cases[f"{w}/{9 * i + j}/{key}"] = row
            print(i, flush=True)
        demand(not src.read(1), "trailing")
    demand(
        tape
        == dict(
            schema="tfcd.orbit-tape.v1",
            protocol=PLAN,
            driver=DRIVER,
            parent=PARENT,
            har=parent["har"],
            archive=digest(archive),
            trace=trace.hexdigest(),
            exact=tape["exact"],
        )
        and len(tape["exact"]) == 810
        and all(type(v) is int and v >= 0 for v in tape["exact"]),
        "history",
    )
    totals, passed = summary(batches)
    return dict(
        schema="tfcd.label-orbit.v1",
        protocol=PLAN,
        parent=PARENT,
        har=parent["har"],
        tape=tape,
        size=COUNT,
        levels=list(SHELLS),
        fields=FIELDS,
        cases=cases,
        batches=totals,
        consistent=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
