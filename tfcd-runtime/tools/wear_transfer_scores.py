"""Recount the frozen comparison separately on each device, retaining sparse return strata."""

import argparse
import json
from pathlib import Path

import numpy as np
from borrow_credit_scores import measure, simulate
from fault_eval import demand
from query_cost_eval import partition
from recipient_eval import ARMS, ROOT
from settled_credit_scores import IDENTIFIERS, paths, read_part
from wear_transfer_eval import BASELINE, DEVICES, PLAN, SHA

from tfcd.artifacts import digest, write


def coverage(rows):
    _, _, _, ix = partition(rows)
    back = ix["world"] == 3
    chosen = back & np.isin(ix["key"], IDENTIFIERS)
    positive = chosen & (ix["delta"] > 0)

    def count(by, n, masks):
        return np.column_stack([np.bincount(by[k], minlength=n) for k in masks])

    people = ix["p"] - 1
    groups = count(ix["group"], 32, (back, chosen, positive, positive & ix["aligned"]))
    events = count(people, 30, (back, chosen, positive))
    clean, loss, aggregate = np.zeros((3, 30), dtype=int)

    def award(ids, steps):
        output = np.zeros(30, dtype=int)
        for i, (take, _) in zip(ids, steps, strict=True):
            output[people[i]] += take * ix["delta"][i]
        return output

    for ids in paths(rows, ix["key"]):
        if not back[ids[0]]:
            continue
        sequence = [(int(ix["key"][j]), bool(positive[j])) for j in ids]
        due, actions = simulate(sequence, "am")
        nominal = award(ids, actions)
        floor = nominal.copy()
        for err in range(1, due + 1):
            _, other = simulate(sequence, "am", err)
            floor = np.minimum(floor, award(ids, other))
        clean += nominal
        loss = np.maximum(loss, nominal - floor)
        aggregate += floor
    covered = bool(np.all(groups[:, 1] > 0) and np.all(events[:, 1] > 0))
    return dict(
        cells=groups.tolist(),
        people=np.column_stack((events, clean, clean - loss, aggregate)).tolist(),
        covered=covered,
        impossible=np.flatnonzero(groups[:, 3] == 0).tolist(),
    )


def summary(rows):
    demand(len(rows) and np.all((rows[:, 2] >= 9) & (rows[:, 2] <= 32)), "trial")
    comparison = measure(rows)
    slices = coverage(rows)
    people = np.asarray(slices["people"])
    for i, k in enumerate(("clean", "single", "stream"), 3):
        risk = comparison["methods"]["am"]["risk"][k]
        demand(
            int(people[:, i].min()) == risk["minimum"]
            and int(sum(people[:, i] >= 0)) == risk["protected"],
            "recipient accounting",
        )
    return dict(comparison=comparison, returns=slices, passed=comparison["passed"] and slices["covered"])


def score(folder):
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        digest(ROOT / "research/WEAR_TRANSFER_PROTOCOL.md") == trace["protocol"] == PLAN
        and digest(ROOT / "research/evidence/borrow-credit.json") == trace["prior"] == BASELINE
        and trace["source"] == SHA
        and trace["draws"] == [9, 32],
        "source",
    )
    devices = {}
    for device in DEVICES:
        part = trace["devices"][device]
        rows = read_part(folder / (device + ".bin.gz"), part)
        demand(
            np.all(rows[:, 0] < 2) and part["streams"] == 15360 and part["ticks"] == 10444800, "capture"
        )
        devices[device] = {}
        for i, name in enumerate(ARMS):
            result = summary(rows[rows[:, 0] == i])
            devices[device][name] = result
            print(device, name, result["comparison"]["events"], result["passed"], flush=True)
    passed = all(v["passed"] for group in devices.values() for v in group.values())
    return dict(schema="tfcd.wear-transfer.v1", trace=trace, devices=devices, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write(args.folder / "wear-transfer.json", score(args.folder))
