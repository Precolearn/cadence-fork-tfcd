"""Compare every available context with a pair chosen from predictions alone."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from context_shift_scores import alarm, leaders
from fault_eval import demand
from rank_repeat_eval import ARMS, PLAN, PRIOR, WIDTH, inputs

from tfcd.artifacts import digest, write


def pairs(bank):
    """Return candidate indexes in column order, then index of most differing pair."""
    demand(
        len(bank) >= 20 and bank.ndim == 2 and bank.shape[1] > 0 and np.all((bank == 0) | (bank == 1)),
        "context",
    )
    a, b = np.triu_indices(bank.shape[1], 1)
    distance = (bank[:20, a] != bank[:20, b]).sum(0)
    return a, b, int(distance.argmax()) if len(a) else None


def first_pair(errors, a, b):
    """Report time t uses receipts [0,t). A single correction can bridge a gap of two."""
    c = np.vstack((np.zeros(errors.shape[1], dtype=int), errors.cumsum(axis=0, dtype=int)))
    d = c[:, a] - c[:, b]
    window = d[40:-1] - d[20:-21]
    origin = d[20]
    meets = ((origin > 2) & (window < -2)) | ((origin < -2) & (window > 2))
    return np.where(meets.any(0), 40 + meets.argmax(0), 0)


def path(bank, truth, k):
    a, b, idx = pairs(bank)
    hits = (bank[:20] == truth[:20, None]).sum(0)
    full = leaders(bank[:20] != truth[:20, None], True)
    row = dict(
        width=len(hits),
        all_best=int(hits.max()),
        all_tie=int(full.sum() > 1),
        pair_best=-1,
        pair_tie=0,
        positions=[],
        times=[],
        means=[],
    )
    if idx is not None:
        p, q = int(a[idx]), int(b[idx])
        row.update(
            positions=[p, q],
            pair_best=int(max(hits[p], hits[q])),
            pair_tie=int(abs(int(hits[p]) - int(hits[q])) <= 2),
        )
    for case in range(3):
        shown = truth.copy()
        if case:
            shown[k : (k + 1 if case == 1 else None)] ^= 1
        errors = bank != shown[:, None]
        t = alarm(errors, "rank")
        first = first_pair(errors, a, b)
        at = int(first[idx]) if idx is not None else 0
        if idx is not None:
            demand(at == alarm(errors[:, row["positions"]], "rank"), "pair reduction")
        row["times"].append([t, at])
        eligible = (first > k) & (first <= k + 42) if case == 2 else first > 0
        row["means"].append([int(eligible.sum()), len(first)])
    row["cut"] = k
    return row


def status(row, j):
    return [
        (t > 0 if world < 2 else row["cut"] < t <= row["cut"] + 42)
        for world, times in enumerate(row["times"])
        for t in [times[j]]
    ]


def counts(rows, j):
    a, b, c = map(int, np.array([status(row, j) for row in rows], dtype=int).reshape(-1, 3).sum(0))
    n = len(rows)
    key = "pair" if j else "all"
    return dict(
        n=n,
        missing=sum(r[key + "_best"] < 0 for r in rows),
        ties=sum(r[key + "_tie"] for r in rows),
        fixed=a,
        fault=b,
        within=c,
        passed=bool(n and max(a, b) * 20 <= n and c * 20 >= 19 * n),
    )


def aggregate(rows):
    res = {}
    for j, key in enumerate(("all", "pair")):
        res[key] = dict(
            total=counts(rows, j),
            blocks=[counts(rows[i : i + 80], j) for i in range(0, 320, 80)],
            low=counts([r for r in rows if 0 <= r[key + "_best"] < 16], j),
            high=counts([r for r in rows if r[key + "_best"] >= 16], j),
        )
    overlap = np.zeros((3, 4), int)
    for r in rows:
        for case, (a, b) in enumerate(zip(status(r, 0), status(r, 1), strict=True)):
            overlap[case, int(a) + 2 * int(b)] += 1
    res["paired"] = overlap.tolist()
    sums = []
    for case in range(3):
        num = sum((Fraction(a, b) for r in rows for a, b in [r["means"][case]] if b), Fraction())
        sums.append([num.numerator, num.denominator])
    res["equal_pairs"] = sums
    res["widths"] = [sum(r["width"] == w for r in rows) for w in range(1, 9)]
    res["trace"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return res


def score(har, folder):
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(trace["har"] == digest(har), "source")
    test = [(coord, y) for coord, _, _, _, _, y in inputs(har)]
    study = {}
    signed = hashlib.sha256()
    with gzip.open(folder / "revisit.bin.gz") as stream:
        for arm in ARMS:
            separated = {"A": [], "B": []}
            for key, y in test:
                raw = stream.read(WIDTH)
                demand(len(raw) == WIDTH and tuple(raw[:3]) == key, "path")
                signed.update(raw)
                bank = np.frombuffer(raw[3:963], "u1").reshape(120, 8)
                count = int((bank[0] != 255).sum())
                demand(np.all(bank[:, count:] == 255) and max(raw[963:]) <= 1, "malformed")
                for w, tag in enumerate(("A", "B")):
                    separated[tag].append(path(bank[:, :count], y ^ w, key[-1]))
            study[arm] = separated
            print("Scored", arm, flush=True)
        demand(not stream.read(1) and signed.hexdigest() == trace["records"], "data")
    layouts = {arm: {w: aggregate(data) for w, data in groups.items()} for arm, groups in study.items()}
    matched = {}
    for w in ("A", "B"):
        matched[w] = {}
        for name, low, high in (("low", 0, 16), ("high", 16, 21)):
            common = [
                i for i in range(320) if all(low <= study[a][w][i]["pair_best"] < high for a in ARMS)
            ]
            matched[w][name] = {a: counts([study[a][w][i] for i in common], 1) for a in ARMS}
    passed = all(
        block["passed"] for side in layouts["dual64"].values() for block in side["all"]["blocks"]
    )
    return dict(
        schema="tfcd.rank-repeat.v1",
        protocol=PLAN,
        prior=PRIOR,
        trace=trace,
        layouts=layouts,
        matched=matched,
        passed=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    write(args.folder / "rank-repeat.json", score(args.har, args.folder))
