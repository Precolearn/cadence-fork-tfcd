"""Account for every clean and single-error path under both phase rotations."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from fault_eval import demand
from review_window_eval import history
from rotation_eval import CAPACITY, LAYOUTS, PARENT, PROTOCOL, clock, sources
from silence_scores import single
from single_fault_scores import read_family

from tfcd.artifacts import fixture, write

FIELDS = ["sites", "clean_late", "latest_by_42", "peak"] + [
    rule + "_" + kind
    for rule in ("never", "negative", "recent", "all")
    for kind in ("extra", "late", "hold", "either")
]


def first(right, cuts):
    # Elapsed steps until the first 19 of 20, or zero if no such window ends by step 42.
    counts = right.cumsum(axis=1)
    starts = cuts[:, None] + np.arange(23)
    enough = counts[:, starts + 19] - counts[:, starts - 1] >= 19
    return np.where(enough.any(axis=2), enough.argmax(axis=2) + 20, 0)


def inspect(batch, y, hold, cuts, plan):
    a, q, read = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(q[0])
    scheduled = np.flatnonzero(plan)
    following = np.r_[scheduled, 680][np.searchsorted(scheduled, sites, side="right")]
    demand(np.max(following - np.r_[-1, sites[:-1]]) <= 16, "two periods")
    right = a == y
    ok = right[0, sites]
    open_error = (~ok) & (history(ok) > 3)
    attained = first(right, cuts)
    relevant = np.r_[True, open_error]
    latest = int(attained[relevant].max())
    values = (read == hold).sum(axis=1)
    n, hits, table, peak, prices = single(batch, y, hold, plan, cuts)
    demand(np.array_equal(table[2], table[4]), "timing condition changed reviews")
    late = np.any((attained[1:] == 0) & (attained[0] > 0), axis=1) & open_error
    below = (values[1:] < values[0]) & open_error
    demand(
        (hits, int(late.sum()), int(below.sum()))
        == (int((attained[0] > 0).sum()), int(table[2, 1]), int(table[2, 2])),
        "recovery",
    )
    examples = {}
    for key, choose in [("clean", np.array([not attained[0].all()])), ("late", late), ("hold", below)]:
        if choose.any():
            j = 0 if key == "clean" else int(choose.argmax()) + 1
            examples[key] = dict(
                time=int(sites[j - 1]) if j else None,
                prior=attained[0].tolist(),
                observed=attained[j].tolist(),
                held=[int(values[0]), int(values[j])],
            )
    return [n, 4 - hits, latest, peak, *table[[0, 1, 2, 5], :4].ravel().tolist()], prices, examples


def judge(row):
    return row[1] == 0 and row[15] == 0 and 4 * row[12] <= row[0]


def detail(path, base):
    digest = hashlib.sha256()
    costs = hashlib.sha256()
    cases = {}
    rows = []
    passed = []
    with gzip.open(path, "rb") as f:
        for r in range(64):
            for s in range(8):
                cuts, plan = clock(r, s)
                entry = []
                for i in range(20):
                    truth = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
                    family = read_family(f, digest)
                    values, fees, examples = inspect(family, truth, base[(i + 10) % 20], cuts, plan)
                    entry.append(values)
                    costs.update(fees)
                    for key, record in examples.items():
                        cases.setdefault(key, dict(row=r, shift=s, founder=200 + i, **record))
                values = np.array(entry)
                summary = values.sum(axis=0)
                summary[2:4] = values[:, 2:4].max(axis=0)
                rows.append(summary.tolist())
                passed.append(judge(rows[-1]))
            print("Scored", r, "shifts passed", sum(passed[-8:]), flush=True)
        demand(not f.read(1), "extra record")
    qualified = [r for r in range(64) if all(passed[8 * r : 8 * r + 8])]
    return dict(
        trace=digest.hexdigest(),
        costs=costs.hexdigest(),
        rows=rows,
        passed=passed.count(True),
        qualified=qualified,
        examples=cases,
    )


def compare(paths):
    sources()
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    layouts = {key: detail(path, base) for key, path in zip(LAYOUTS, paths, strict=True)}
    common = sorted(set(layouts["native"]["qualified"]) & set(layouts["dual64"]["qualified"]))
    return dict(
        schema="tfcd.rotation.v1",
        protocol=PROTOCOL,
        capacity=CAPACITY,
        parent=PARENT,
        fields=FIELDS,
        layouts=layouts,
        common=common,
        passed=len(common) == 64,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=2)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, compare(args.paths))
