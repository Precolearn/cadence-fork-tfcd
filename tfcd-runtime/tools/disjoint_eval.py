"""Check the fixed startup schedule across disjoint people, disjoint windows and matched capacities."""

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import har_eval
import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from confirmed_eval import Confirmed, audit
from fault_eval import demand, save
from paired_eval import DelayedNeighbors, matched
from quorum_scores import unpack
from reference_eval import every_other
from validity_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "28eb6e55aef907068f0ada046a1eb5b657973a3963b39433347420932ffe7573"
PROTOCOL = ROOT / "research/DISJOINT_PROTOCOL.md"
SEED = 25122594
VARIANTS = ("native", "dual64", "knn48", "knn64")


def banks(har):
    demand(digest(har) == har_eval.SHA, "source")
    rows = {}
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as source:
        for part in ("train", "test"):
            x, y, people = har_eval.load(source, part)
            with source.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as f:
                users = np.loadtxt(f, dtype=int)
            for p in sorted(people):
                demand(p not in rows, "overlapping people")
                use = np.flatnonzero((users == p) & np.isin(y, [hard.SIT, hard.STAND]))
                ids = use[every_other(y[use] - hard.SIT)]
                rows[p] = (x[ids], y[ids] - hard.SIT, np.full(len(ids), p))
    demand(set(rows) == set(range(1, 31)), "population")
    all_windows = np.concatenate([row[0] for row in rows.values()])
    left, right = ({v.tobytes() for v in half} for half in np.split(all_windows, 2, axis=1))
    demand(not (left & right) and len(left) == len(right) == len(all_windows), "overlap")
    groups = []
    for first in (2, 1):
        windows, bits, owners = map(
            np.concatenate, zip(*(rows[k] for k in range(first, 31, 2)), strict=True)
        )
        demand(np.bincount(bits).tolist() == [447, 481], "coverage")
        groups.append((hard.har_features(windows), bits, owners))
    return groups


def selection(bits, rep, i, side):
    rng = np.random.default_rng([SEED, rep, i, side])
    indices = np.concatenate([rng.choice(np.flatnonzero(bits == b), 340, replace=False) for b in (0, 1)])
    rng.shuffle(indices)
    return indices


def tasks(folder, har):
    groups = banks(har)
    models = fixture()[0]
    for side in (1, 0):
        first, last = groups[side], groups[1 - side]
        observed, held, _, _ = hard.zscore(first[0], last[0])
        for world, reverse in (("fixed", False), ("reversing", True)):
            for rep in range(3):
                for i, model in enumerate(models):
                    ids = selection(first[1], rep, i, side)
                    other = selection(last[1], rep, i, 1 - side)
                    y = first[1][ids] ^ np.array([hard.rule_at(t, reverse) for t in range(680)])
                    yield (
                        folder,
                        side,
                        world,
                        rep,
                        i,
                        model,
                        hard.finite_inputs(observed[ids]),
                        y,
                        hard.finite_inputs(held[other]),
                        last[1][other],
                        first[2][ids],
                        last[2][other],
                    )


def simulate(job):
    folder, side, world, rep, i, model, x, y, hold, *_ = job
    seed = [SEED, rep, i]
    phase = int(np.random.default_rng([*seed, 2]).integers(4))
    plan = set(range(64)) | set(range(phase, 680, 4))
    u = np.random.default_rng([*seed, 3]).random((680, 5))
    out = []
    for name in VARIANTS:
        agent = (
            DelayedNeighbors(int(name[3:]))
            if name.startswith("knn")
            else Confirmed(model, folder / name / "target/release/libtfcd_s1.so")
        )
        row = audit(agent, x, y, hold, plan, u, "lag4", burst=2)
        for cap in (48, 64):
            row[f"k{cap}"] = matched(x, hold, row, cap)
        out.append(dict(side=side, world=world, rep=rep, i=i, variant=name, case="lag4", **row))
    return out


def collect(cell, row, job):
    _, _, _, _, _, _, _, labels, _, other, users, held = job
    name = row["variant"]
    query = unpack(row, "queries")
    right = unpack(row, "actions") == labels
    wrong = np.count_nonzero(query & (unpack(row, "judgments") != right))
    cell.setdefault("cost", {}).setdefault(name, Counter()).update(
        queries=int(query.sum()), votes=row["votes"], wrong=int(wrong), accepted=row["accepted"]
    )
    for metric, key, target, ids, lo in (
        ("stream", "actions", labels, users, 60),
        ("hold", "hold", other, held, 0),
    ):
        score = cell.setdefault(metric, {}).setdefault(name, {})
        responses = dict(pick=row, k48=row["k48"], k64=row["k64"])
        hits = {k: unpack(v, key)[lo:] == target[lo:] for k, v in responses.items()}
        for p in np.unique(ids):
            mask = ids[lo:] == p
            score.setdefault(str(p), Counter()).update(
                n=int(mask.sum()), **{k: int(h[mask].sum()) for k, h in hits.items()}
            )


def summarize(cell):
    results = {}
    for metric in ("stream", "hold"):
        by_model = cell[metric]
        for name in ("native", "dual64"):
            own = by_model[name]
            users = sorted(own, key=int)

            def vector(source, key, by_model=by_model, users=users):
                return np.array([by_model[source][p][key] for p in users])

            n = vector(name, "n")
            hit = vector(name, "pick")
            demand(
                len(users) == 15 and min(n) > 0 and n.sum() == (37200 if metric == "stream" else 40800),
                "people",
            )
            totals = {"pick": int(hit.sum())}
            for cap in ("48", "64"):
                totals["same" + cap] = int(vector(name, "k" + cap).sum())
                totals["own" + cap] = int(vector("knn" + cap, "pick").sum())
            delta = (hit - vector("knn64", "pick")) / n
            samples = np.random.default_rng(SEED + 1).choice(delta, size=(10000, 15))
            ci = np.percentile(samples.mean(axis=1), [2.5, 97.5])
            tests = {k: int(hit.sum()) >= v for k, v in totals.items() if k != "pick"}
            tests["floor"] = bool(ci[0] >= -0.02)
            results.setdefault(name, {})[metric] = dict(
                n=int(n.sum()),
                counts=totals,
                tests=tests,
                mean=round(float(delta.mean()), 12),
                ci95=ci.round(12).tolist(),
            )
    for name, metrics in results.items():
        within = cell["cost"][name]["queries"] <= 20400
        metrics["passed"] = within and all(all(metrics[k]["tests"].values()) for k in ("stream", "hold"))
        metrics["budget"] = within
    return results


def evaluate(har, folder, workers):
    demand(digest(PROTOCOL) == PLAN, "frozen study")
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("native", "dual64"):
        compile_variant(folder, name)
    groups = {}
    jobs = list(tasks(folder, har))
    ledger = folder / "events.jsonl"
    count = 0
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        ledger.open("x", encoding="ascii", newline="\n") as f,
    ):
        for job, records in zip(jobs, pool.map(simulate, jobs), strict=True):
            for row in records:
                group = groups.setdefault(f"{row['side']}/{row['world']}", {})
                collect(group, row, job)
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                count += 1
            if count % 80 == 0:
                print("Scored", count, flush=True)
    demand(digest(PROTOCOL) == PLAN and len(groups) == 4 and count == 960, "coverage")
    checks = {k: summarize(g) for k, g in groups.items()}
    passed = all(v["dual64"]["passed"] for v in checks.values())
    save(
        folder / "disjoint.json",
        dict(
            protocol=PLAN,
            trace=digest(ledger),
            har=digest(har),
            streams=count,
            groups=groups,
            checks=checks,
            passed=passed,
        ),
    )
    print("All disjoint criteria met", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.har, args.folder, args.workers)
