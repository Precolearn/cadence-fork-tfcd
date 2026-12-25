"""Rebuild the hard inputs and bound switch scores by independent segment optimization."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from check_capacity import CAPS
from check_context_lock import ROOT, bank, check, sample, validate

from tfcd.artifacts import digest, fixture

BUDGETS = [0, 1, 2, 4, 8, 16]
SHAPES = {"net3": 7, "net8": 17, "last3": 27, "detail3": 64, "state": 256}
PLAN = "46d1e5a84b40ee3e3160286f0cb6c6d144219ddbf435ead58a095b81811badf0"
BASE = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"


def segments(a, h, budgets=BUDGETS):
    """For each prefix, try every start of the last constant segment, including an empty one."""
    left = np.r_[0, np.cumsum(a, dtype=np.int64)]
    right = np.r_[0, np.cumsum(h, dtype=np.int64)]
    x, y = left, right
    values = [int(max(x[-1], y[-1]))]
    for _ in range(max(budgets)):
        x, y = (left + np.maximum.accumulate(y - left), right + np.maximum.accumulate(x - right))
        values.append(int(max(x[-1], y[-1])))
    return [values[k] for k in budgets]


def digits(v):
    return np.frombuffer(v.encode("ascii"), dtype=np.uint8).astype(int) - 48


def fields(trial, arm):
    y = digits(trial["truth"])
    path = trial["paths"][arm]
    a = digits(path["action"])
    h = digits(path["local"])
    outcome = 2 * (a == y) + (h == y)
    context = digits(path["context"])
    scores = (a == y).astype(int) - (h == y).astype(int)
    # Each column at t is a function of t-8 ... t-1. The two initial forced actions
    # cannot enter the earliest comparison at t=60.
    last = np.lib.stride_tricks.sliding_window_view(scores[:-1], 8)[52:]
    detail = np.lib.stride_tricks.sliding_window_view(outcome[:-1], 3)[57:] @ [1, 4, 16]
    index = dict(
        net3=3 + last[:, -3:].sum(axis=1),
        net8=8 + last.sum(axis=1),
        last3=(last[:, -3:] + 1) @ [1, 3, 9],
        detail3=detail,
        state=4 * detail + 2 * a[60:] + (context[60:] != context[59:-1]),
    )
    event = outcome[60:]
    scores = scores[60:]
    conflict = scores != 0
    tables = {
        k: np.bincount(2 * index[k][conflict] + (scores[conflict] > 0), minlength=2 * n).reshape(n, 2)
        for k, n in SHAPES.items()
    }
    return event, tables, segments(event >= 2, (event % 2) == 1)


def load_streams(har, ledger, source):
    evidence = ROOT / "research/evidence"
    hard = evidence / "hard.json"
    check(digest(har) == source["har"] and digest(hard) == source["hard"], "HAR or reference")
    check(digest(ledger) == source["ledger"], "unverified trace")
    samples = bank(har)
    raw = fixture()[1]
    refs = json.loads(hard.read_bytes())["tracks"]
    audit = json.loads((evidence / "audit.json").read_bytes())["arms"]["none"]
    cells = {k: [] for k in source["cells"]}
    with ledger.open() as f:
        for line in f:
            row = json.loads(line)
            family, world, i = row["track"], row["world"], row["index"]
            key = family + "/" + world
            check(i == len(cells[key]), "row order")
            if family == "founders":
                inputs = [(z, (z[:, 1] > z[:, 0]).astype(int)) for z in (raw[i], raw[(i + 10) % 20])]
                ref = {"native_on": audit}
            else:
                inputs = sample(
                    samples, raw, i, family != "margin", draw=25122508 if family == "repeat" else 20000
                )
                ref = {} if family == "repeat" else refs[family][world]["rows"]
            counts = validate(row, inputs, ref, capacities=CAPS)
            check(counts == source["cells"][key]["scores"][i], "sealed row")
            cells[key].append(row)
    check(len(cells) == 7 and all(len(g) == 20 for g in cells.values()), "grid")
    return cells


def scoring(rows, train, ref):
    tags, tables, steps = zip(*rows, strict=True)
    tags = np.array(tags)
    both = int((tags == 3).sum())
    fixed = {}
    transfer = {}
    upper = {}
    for field in SHAPES:
        counts = np.array([r[field] for r in tables])
        total = counts.sum(axis=0)
        upper[field] = int(total.max(axis=1).sum()) + both
        # Build each other-founder training set explicitly. One table for all target regimes.
        trained = np.stack([np.delete(train[field], i, axis=0).sum(axis=0) for i in range(20)])
        pick = trained.argmax(axis=2)
        transfer[field] = int(np.take_along_axis(counts, pick[:, :, None], axis=2).sum()) + both
        if field in ("net3", "net8"):
            first = len(total) // 2 + 1
            fixed["three" if field == "net3" else "eight"] = (
                int(total[:first, 0].sum() + total[first:, 1].sum()) + both
            )
    hist = sum(r["net3"] for r in tables)
    thresholds = [int(hist[:b, 0].sum() + hist[b:, 1].sum()) + both for b in range(8)]
    joint = np.bincount(tags.ravel(), minlength=4).tolist()
    onset = [0] * 4
    if ref["reverse"]:
        early = np.hstack([tags[:, t : t + 20] for t in (100, 240, 360, 500)])
        onset = np.bincount(early.ravel(), minlength=4).tolist()
    solo = dict(A=int((tags >= 2).sum()), H=int((tags % 2).sum()), knn48=ref["knn48"], knn64=ref["knn64"])
    curve = np.sum(steps, axis=0).tolist()
    check(curve == sorted(curve) and curve[-1] <= tags.size - joint[0], "bounded oracle")
    return dict(
        fixed=fixed,
        transfer=transfer,
        upper=upper,
        thresholds=thresholds,
        joint=joint,
        onset=onset,
        solo=solo,
        oracle=int((tags != 0).sum()),
        switches=curve,
        net3=hist.tolist(),
    )


def certify(cells, ref):
    grid = [cells[k + "/" + v] for k in ("real", "repeat") for v in ("fixed", "reversing")]
    counts = {k: 0 for k in ["four", "three", "eight", *SHAPES]}
    viable = []
    for table in product((0, 1), repeat=7):
        hits = [
            sum(pair[b] for b, pair in zip(table, r["net3"], strict=True)) + r["joint"][3] for r in grid
        ]
        viable.append(all(v >= r["solo"][ref] for v, r in zip(hits, grid, strict=True)))
    for r in grid:
        base = r["solo"][ref]
        counts["four"] += r["switches"][3] >= base
        for k, v in (r["fixed"] | r["transfer"]).items():
            counts[k] += v >= max(base, r["solo"]["H"])
    return dict(tables=sum(viable), cells=counts)


def verify(har, ledger, report):
    parent = ROOT / "research/evidence/capacity.json"
    check(
        digest(parent) == BASE and digest(ROOT / "research/NATIVE_CHOICE_PROTOCOL.md") == PLAN,
        "study lineage",
    )
    source = json.loads(parent.read_bytes())
    rows = load_streams(har, ledger, source)
    arms = {}
    for arm in ("native", "dual64"):
        all_rows = {k: [fields(r, arm) for r in series] for k, series in rows.items()}
        train = {
            field: np.stack(
                [
                    all_rows["real/fixed"][i][1][field] + all_rows["real/reversing"][i][1][field]
                    for i in range(20)
                ]
            )
            for field in SHAPES
        }
        cells = {}
        for k, series in all_rows.items():
            base = source["cells"][k]["totals"]
            targets = {ref: base[ref]["correct"] for ref in ("knn48", "knn64")}
            cells[k] = scoring(series, train, dict(**targets, reverse=k.endswith("reversing")))
            check(cells[k]["solo"]["A"] == base[arm]["correct"], "native score")
        arms[arm] = dict(groups=cells, verdict={key: certify(cells, key) for key in ("knn48", "knn64")})
    expected = dict(
        schema="tfcd.native-choice.v1",
        protocol=PLAN,
        parent=BASE,
        ledger=digest(ledger),
        streams=140,
        ticks=95200,
        scored=86800,
        joint_order=["neither", "H", "A", "both"],
        net3_order=["H", "A"],
        budgets=BUDGETS,
        arms=arms,
    )
    check(json.loads(report.read_bytes()) == expected, "choice report")
    print("Verified 140 source traces, 14 cells, all 128 tables and all switch limits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "ledger", "report"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    verify(args.har, args.ledger, args.report)
