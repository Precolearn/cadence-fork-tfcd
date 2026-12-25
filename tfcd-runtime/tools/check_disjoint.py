"""Reconstruct non-overlapping UCI windows, all retrievers, causal timing and person-level counts."""

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
from check_confirmed import schedule
from check_paired import FULL, predictions, review
from check_quorum import MODES, bits, honesty
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

LOCK = "28eb6e55aef907068f0ada046a1eb5b657973a3963b39433347420932ffe7573"


def parse(path):
    raw = []
    seen = set()
    owners = set()
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        for split in ("train", "test"):
            windows, labels, participants = har_eval.load(inner, split)
            require(not owners & participants, "double subject")
            owners.update(participants)
            with inner.open(f"UCI HAR Dataset/{split}/subject_{split}.txt") as f:
                who = np.loadtxt(f, dtype=int)
            visits = Counter()
            for i, (p, y) in enumerate(zip(who, labels, strict=True)):
                if y not in (3, 4):
                    continue
                visits[p, y] += 1
                if not visits[p, y] % 2:
                    continue
                win = windows[i]
                for segment in (win[:64], win[64:]):
                    key = segment.tobytes()
                    require(key not in seen, "repeated half")
                    seen.add(key)
                raw.append((int(p), i, int(y) - 3, win))
    require(owners == set(range(1, 31)), "missing owner")
    raw.sort(key=lambda row: row[:2])
    for parity in (0, 1):
        subset = [r for r in raw if r[0] % 2 == parity]
        data = np.stack([r[3] for r in subset])
        features = np.column_stack((data.mean(axis=1), np.sqrt((data**2).sum(axis=2)).std(axis=1)))
        y = np.asarray([r[2] for r in subset])
        require(np.bincount(y).tolist() == [447, 481], "selection count")
        yield features, y, np.asarray([r[0] for r in subset])


def draw(source, side, rep, i, center, scale):
    x, y, people = source
    rand = np.random.default_rng([25122594, rep, i, side])
    left = rand.choice(np.where(y == 0)[0], size=340, replace=False)
    right = rand.choice(np.where(y == 1)[0], size=340, replace=False)
    k = rand.permutation(np.r_[left, right])
    require(len(set(k)) == 680, "replacement")
    return (x[k] - center) / scale, y[k], people[k]


def recompute(row, person, held, x, y, q, target, plan, noise, cell):
    name = row["variant"]
    good, mask, observed, mistakes, _, admitted = schedule(row, y, plan, noise, burst=2)
    for mode in MODES:
        require(np.array_equal(honesty(good, mask, mode, 0), bits(row, mode)), "reports")
    cell.setdefault("cost", {}).setdefault(name, Counter()).update(
        queries=int(mask.sum()), accepted=admitted, votes=row["votes"], wrong=int(mistakes @ mask)
    )
    picked = np.r_[bits(row, "actions"), bits(row, "hold")]
    flags = {"pick": picked}
    for cap, pred in predictions(x, q, mask, y ^ mistakes):
        key = f"k{cap}"
        near = row[key]
        require(
            np.array_equal(np.r_[bits(near, "actions"), bits(near, "hold")], pred), "matched retrieval"
        )
        if name == "knn" + str(cap):
            require(np.array_equal(picked, pred), "self retrieval")
        flags[key] = pred
    all_truth = np.r_[y, target]
    for t, p in enumerate(np.r_[person, held]):
        if t < 60:
            continue
        metric = "stream" if t < 680 else "hold"
        bucket = cell.setdefault(metric, {}).setdefault(name, {}).setdefault(str(p), Counter())
        bucket["n"] += 1
        for k, vals in flags.items():
            bucket[k] += int(vals[t] == all_truth[t])
    return mask, observed


def check_gates(cells):
    results = {}
    for name in ("native", "dual64"):
        budget = cells["cost"][name]["queries"] * 2 <= 40800
        ok = budget
        metrics = {}
        for phase in ("stream", "hold"):
            rows = cells[phase]
            people = sorted(rows[name], key=int)
            counts = Counter()
            diffs = []
            for p in people:
                trial = rows[name][p]
                n = trial["n"]
                require(n == rows["knn48"][p]["n"] == rows["knn64"][p]["n"] and n > 0, "unpaired")
                counts.update(
                    n=n,
                    pick=trial["pick"],
                    same48=trial["k48"],
                    same64=trial["k64"],
                    own48=rows["knn48"][p]["pick"],
                    own64=rows["knn64"][p]["pick"],
                )
                diffs.append((trial["pick"] - rows["knn64"][p]["pick"]) / n)
            count = counts.pop("n")
            require(len(people) == 15 and count == (40800 if phase == "hold" else 37200), "population")
            idx = np.random.default_rng(25122595).integers(0, 15, (10000, 15))
            dist = np.asarray(diffs)[idx].mean(axis=1)
            ci = np.quantile(dist, [0.025, 0.975])
            tests = {k: counts["pick"] >= counts[k] for k in ("same48", "same64", "own48", "own64")}
            tests["floor"] = bool(ci[0] >= -0.02)
            metrics[phase] = dict(
                counts=counts,
                n=count,
                mean=round(float(np.mean(diffs)), 12),
                ci95=ci.round(12).tolist(),
                tests=tests,
            )
            ok = ok and all(tests.values())
        results[name] = dict(**metrics, budget=budget, passed=ok)
    return results


def verify(har, folder, workers):
    results = json.loads((folder / "disjoint.json").read_bytes())
    ledger = folder / "events.jsonl"
    ref = ROOT / "research/evidence/capacity.json"
    require(
        sha(ROOT / "research/DISJOINT_PROTOCOL.md") == LOCK == results["protocol"]
        and sha(har) == har_eval.SHA == results["har"]
        and sha(ledger) == results["trace"]
        and sha(ref) == FULL,
        "fingerprints",
    )
    source = json.loads(ref.read_bytes())["source"]
    for name in ("native", "dual64"):
        require(
            source[name] == {k: sha(folder / name / "src" / (k + ".rs")) for k in ("actor", "control")},
            "code",
        )
    groups = list(parse(har))
    models = fixture()[0]
    check = {}
    seen = {}
    n = direct = 0
    with ledger.open() as f, ProcessPoolExecutor(max_workers=workers) as pool:
        for side in (1, 0):
            train = groups[side][0]
            avg, scale = train.mean(axis=0), train.std(axis=0)
            for world in ("fixed", "reversing"):
                key = f"{side}/{world}"
                cell = seen[key] = {}
                jobs = []
                for rep in range(3):
                    for i, model in enumerate(models):
                        x, y, p = draw(groups[side], side, rep, i, avg, scale)
                        h, labels, other = draw(groups[1 - side], 1 - side, rep, i, avg, scale)
                        require(not set(p) & set(other), "leakage")
                        if world == "reversing":
                            y[160:300] ^= 1
                            y[420:560] ^= 1
                        phase = int(np.random.default_rng([25122594, rep, i, 2]).integers(0, 4))
                        plan = [t for t in range(680) if t < 64 or t % 4 == phase]
                        noise = np.random.default_rng([25122594, rep, i, 3]).uniform(size=(680, 5))
                        for v in ("native", "dual64", "knn48", "knn64"):
                            entry = json.loads(next(f))
                            require(
                                (
                                    entry["side"],
                                    entry["world"],
                                    entry["rep"],
                                    entry["i"],
                                    entry["variant"],
                                    entry["case"],
                                )
                                == (side, world, rep, i, v, "lag4"),
                                "trial order",
                            )
                            mask, observed = recompute(
                                entry, p, other, x, y, h, labels, plan, noise, cell
                            )
                            if v in ("native", "dual64"):
                                jobs.append((folder, v, entry, model, x, h, mask, observed))
                            n += 1
                direct += sum(pool.map(review, jobs))
                check[key] = check_gates(cell)
                print("Checked", key, n, direct, flush=True)
        require(not f.read() and n == 960 == results["streams"] and direct == 480, "coverage")
    require(
        seen == results["groups"]
        and check == results["checks"]
        and results["passed"] == all(v["dual64"]["passed"] for v in check.values()),
        "summary",
    )
    print("Verified disjoint", n, direct, results["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.har, args.folder, args.workers)
