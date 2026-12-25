"""Repeat a fixed HAR comparison. Keep per-person counts, never a separate per-person learner."""

import argparse
import hashlib
import json
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from choice_transfer_eval import batches
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from recent_confirmation_eval import uses
from switch_direction_eval import CASES, sequences

from tfcd.artifacts import digest, fixture, write

PLAN = "0379fad6cd031bec7a6b93638569e685c14226bae9b1da20d7b04834d7f0f43e"
PARENT = "213d0fa6aebbc31c1ed104c8a95c486d6571c55ef22ec49845f64708ad1b4e72"
COLUMNS = (
    "n",
    "A",
    "H",
    "knn48",
    "knn64",
    "CH",
    "CA",
    "MH",
    "MA",
    "C3",
    "past",
    "now",
    "used",
    "neither",
    "H_only",
    "C_only",
    "both",
)
PHASES = (*CASES, "aligned", "away")


def neighbors(x, length):
    indices = np.arange(len(x))[:, None] - np.arange(length, 0, -1)
    distance = np.square(x[:, None, :] - x[indices.clip(min=0)]).sum(axis=2)
    distance[indices < 0] = np.inf
    ranks = np.lexsort((-indices, distance), axis=1)
    return np.take_along_axis(indices, ranks[:, :5], axis=1)


def predict(ids, reported):
    yes = (reported[ids.clip(min=0)] * (ids >= 0)).sum(axis=1)
    n = (ids >= 0).sum(axis=1)
    newest = ids.max(axis=1)
    return np.where(2 * yes == n, (n != 0) & (reported[newest.clip(min=0)] > 0), 2 * yes > n)


def ledger(out, truth, shown, ids):
    chosen, _, _ = uses(out, shown)
    a, h, c, m = out[:, 4:8].T
    votes = np.column_stack(
        [
            a,
            h,
            *(predict(ix, shown) for ix in ids),
            *(
                np.where(chosen[:, k], source, base)
                for k, source, base in (
                    (0, c, h),
                    (8, c, a),
                    (9, m, h),
                    (10, m, a),
                    (4, c, h),
                    (3, c, h),
                    (2, c, h),
                )
            ),
        ]
    )
    use = chosen[:, 0]
    label = 2 * (c == truth) + (h == truth)
    counts = np.column_stack(
        [
            np.ones(len(c), dtype=bool),
            votes == truth[:, None],
            use,
            *(use & (label == b) for b in range(4)),
        ]
    )
    return votes.astype("u1"), counts.astype("u1")


def passed(block):
    results = {}
    for method in ("CH", "CA", "MH", "MA", "C3", "past", "now"):
        base = "A" if method in ("CA", "MA") else "H"
        diffs = {k: v[COLUMNS.index(method)] - v[COLUMNS.index(base)] for k, v in block.items()}
        results[method] = all(diffs[k] >= 0 for k in CASES) and diffs["aligned"] > 0
    results["specific"] = results["CH"] and all(
        block[k][5] >= max(block[k][7], block[k][9]) for k in CASES
    )
    return results


def one_direction(lib, models, data, side):
    train, hold = data[side], data[1 - side]
    a, b, _, _ = hard_eval.zscore(train[0], hold[0])
    groups = ((a, *train[1:]), (b, *hold[1:]))
    persons = sorted(set(int(p) for p in hold[2]))
    demand(len(persons) == 15, "receiver count")
    totals = np.zeros((2, 6, 31, len(COLUMNS)), dtype=np.int64)
    blocks = [[], []]
    for pack in range(8):
        first = 9 + 3 * pack
        summary = np.zeros((2, 6, len(COLUMNS)), dtype=np.int64)
        logs = [hashlib.sha256(), hashlib.sha256()]
        n = 0
        for rep, i, r, worlds, z, mask, sign in sequences(
            lib, models, data, side, range(first, first + 3)
        ):
            n += 1
            _, (x, actual, owners) = batches(groups, rep, i, side)
            demand(np.array_equal(actual, z), "wrong receiver")
            ids = [neighbors(x, size) for size in (48, 64)]
            logs[r].update(bytes.fromhex(sign))
            for g, key in enumerate(CASES):
                out, truth, shown = worlds[key]
                votes, counts = ledger(out, truth, shown, ids)
                logs[r].update(votes.tobytes())
                logs[r].update(counts.tobytes())
                phases = [(g, 0)]
                if key == "return":
                    phases.extend([(4, 2 - r), (5, r + 1)])
                for p, col in phases:
                    take = mask[:, col]
                    summary[r, p] += counts[take].sum(0, dtype=np.int64)
                    np.add.at(totals[r, p], owners[take], counts[take])
        demand(n == 120, "replications")
        for r in range(2):
            rows = dict(zip(PHASES, summary[r].tolist(), strict=True))
            demand(all(v[0] == (37200 if k in CASES else 1200) for k, v in rows.items()), "phase length")
            blocks[r].append(dict(trace=logs[r].hexdigest(), worlds=rows, passed=passed(rows)))
    result = {}
    for r in range(2):
        by_person = {}
        for p, phase in enumerate(PHASES):
            whole = np.sum([np.array(b["worlds"][phase]) for b in blocks[r]], axis=0)
            demand(np.array_equal(totals[r, p, persons].sum(0), whole), "population accounting")
            for v in totals[r, p, persons]:
                demand(v[5] - v[2] == v[15] - v[14] and v[12] == sum(v[13:]), "shares")
            by_person[phase] = {str(j): totals[r, p, j].tolist() for j in persons}
        result[str(r)] = dict(batches=blocks[r], people=by_person)
    return result


def compute(har, folder):
    prior = ROOT / "research/evidence/recent-confirmation.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/CONFIRMATION_REPEAT_PROTOCOL.md") == PLAN,
        "controls",
    )
    demand(digest(har) == json.loads(prior.read_bytes())["har"], "HAR archive")
    expected = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    people = banks(har)
    models = fixture()[0]
    folder.mkdir(exist_ok=False)
    result = {}
    for kind in ("native", "dual64"):
        lib = compile_variant(folder, kind)
        demand(
            {k: digest(folder / kind / "src" / (k + ".rs")) for k in ("actor", "control")}
            == expected[kind],
            "layout",
        )
        for side in (0, 1):
            key = kind + "/" + str(side)
            result[key] = one_direction(lib, models, people, side)
            print("Repeated", key, flush=True)
    return dict(
        schema="tfcd.confirmation-repeat.v1",
        parent=PARENT,
        protocol=PLAN,
        har=digest(har),
        columns=list(COLUMNS),
        cells=result,
        streams=15360,
        ticks=10444800,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "confirmation-repeat.json", compute(args.har, args.folder))
