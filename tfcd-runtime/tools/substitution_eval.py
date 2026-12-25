"""Substitute each source while holding decision times, confirmed answers and local history fixed."""

import argparse
import json
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from applicability_models import Neighbors
from disjoint_eval import banks, selection
from fault_eval import demand, save
from handover_eval import REFERENCE, SOURCE, fixed_schedule
from quorum_eval import pack
from quorum_scores import unpack
from validity_eval import ROOT

from tfcd.artifacts import digest

PLAN = "6f7967130f3096a6c6cd921e3d63777a3f7a426890f46cb356dee558cde7292e"
PROTOCOL = ROOT / "research/SUBSTITUTION_PROTOCOL.md"
SEED = 25122603
CASES = ("even", "random", "late", "common", "stale")
BANKS = ("dual", "matched", "own", "native", "early", "short", "opposite")


def providers(path):
    table = {}
    with path.open(encoding="ascii") as f:
        for line in f:
            row = json.loads(line)
            key = (1 - row["side"], row["world"], row["rep"], row["i"])
            sources = table.setdefault(key, {})
            name = row["variant"]
            if name == "dual64":
                sources["dual"] = unpack(row, "hold")
                sources["matched"] = unpack(row["k64"], "hold")
            if name in ("native", "knn64"):
                sources["native" if name == "native" else "own"] = unpack(row, "hold")
    demand(len(table) == 240 and all(set(v) == set(BANKS[:4]) for v in table.values()), "sources")
    return table


def draw(key, purpose):
    return np.random.default_rng([SEED, *key, purpose])


def assemble(har, donor):
    faculty = providers(donor)
    groups = banks(har)
    for side in range(2):
        x, y, who = groups[side]
        training = groups[1 - side][0]
        z = (x - training.mean(axis=0)) / training.std(axis=0)
        for rep in range(3):
            for i in range(20):
                key = (side, rep, i)
                order = draw(key, 1).permutation(680)
                idx = selection(y, rep, i, side)[order]
                timer = draw(key, 2)
                cuts = [int(timer.integers(begin, begin + 64)) for begin in (128, 268, 388, 528)]
                fixed = y[idx]
                changed = fixed.copy()
                for lo, hi in (cuts[:2], cuts[2:]):
                    changed[lo:hi] ^= 1
                sources = {
                    past: {name: values[order] for name, values in faculty[side, past, rep, i].items()}
                    for past in ("fixed", "reversing")
                }
                yield key, z[idx], fixed, changed, cuts, sources, who[idx]


def responses(key, case, fixed, target):
    phase = int(draw(key, 3).integers(616))
    plan = fixed_schedule(phase)
    if case == "random":
        plan = set(range(64)) | set(draw(key, 5).choice(np.arange(64, 680), 276, replace=False))
    mask = np.array([t in plan for t in range(680)])
    bugs = draw(key, 4).random((680, 5)) < 0.01
    if case == "common":
        rows = draw(key, 6).random(680) < 0.2
        bugs[rows] = bugs[rows, :1]
    elif case == "stale":
        bugs[:, :3] ^= (fixed != target)[:, None]
    votes = reported = wrong = 0
    labels = np.zeros_like(target)
    for t in sorted(plan):
        scores = [0, 0]
        for fault in bugs[t]:
            reported = int(target[t]) ^ int(fault)
            scores[reported] += 1
            votes += 1
            if scores[reported] == 3:
                break
        labels[t] = reported
        wrong += int(reported != target[t])
    demand(mask.sum() == 340 and 1020 <= votes <= 1700, "budget")
    return mask, labels, votes, wrong


def simulate(x, sources, mask, labels, lag):
    memories = [Neighbors(64), Neighbors(64), Neighbors(16)]
    records = {}
    for t, point in enumerate(x):
        local, first, last = (m.predict(point) for m in memories)
        records.setdefault("local", []).append(local)
        records.setdefault("early", []).append(first)
        records.setdefault("short", []).append(last)
        j = t - lag
        if j >= 0 and mask[j]:
            for idx, memory in enumerate(memories):
                if idx != 1 or len(memory.rows) < 64:
                    memory.learn(x[j], 0, labels[j] == 0)
    paths = {name: np.array(a) for name, a in records.items()}
    paths["opposite"] = 1 - paths["local"]
    paths.update(sources)
    for name in BANKS:
        paths["use_" + name] = choose(paths[name], paths["local"], mask, labels, lag)
    return paths


def choose(c, h, mask, labels, lag):
    recent = deque(maxlen=3)
    result = []
    for t in range(len(h)):
        result.append(c[t] if sum(recent) > 0 else h[t])
        j = t - lag
        if j >= 0 and mask[j]:
            recent.append(int(c[j] == labels[j]) - int(h[j] == labels[j]))
    return np.array(result, dtype=np.int8)


def trial(data):
    key, x, fixed, changed, cuts, sources, _ = data
    out = []
    for case in CASES:
        lag = 8 if case == "late" else 4
        for world, y in (("fixed", fixed), ("reversing", changed)):
            mask, reports, votes, wrong = responses(key, case, fixed, y)
            for past, source in sources.items():
                decisions = simulate(x, source, mask, reports, lag)
                record = dict(
                    case=case,
                    key=key,
                    world=world,
                    past=past,
                    cuts=cuts,
                    queries=pack(mask),
                    labels=pack(reports),
                    votes=votes,
                    wrong=wrong,
                    actions={k: pack(v) for k, v in decisions.items()},
                )
                out.append(record)
    return out


def collect(cell, row, users, y):
    h = unpack(row["actions"], "local")[60:]
    cost = cell.setdefault("cost", Counter())
    cost.update(queries=int(unpack(row, "queries").sum()), votes=row["votes"], wrong=row["wrong"])
    people = cell.setdefault("people", {})
    populations = {str(p): users[60:] == p for p in set(users)}
    for p, population in populations.items():
        people.setdefault(p, Counter()).update(n=int(population.sum()))
    for name in row["actions"]:
        a = unpack(row["actions"], name)[60:]
        right = a == y[60:]
        switches = a != h
        cell.setdefault("total", {}).setdefault(name, Counter()).update(
            hits=int(right.sum()), uses=int(switches.sum()), wins=int((switches & right).sum())
        )
        for p, population in populations.items():
            people[p][name] += int(right[population].sum())


def score(cell, changing):
    people = [v for _, v in sorted(cell["people"].items(), key=lambda p: int(p[0]))]
    demand(
        len(people) == 15
        and sum(row["n"] for row in people) == 37200
        and cell["cost"]["queries"] == 20400,
        "coverage",
    )
    counts = cell["total"]
    primary = counts["use_dual"]["hits"]
    for v in counts.values():
        v["gain"] = v["hits"] - counts["local"]["hits"]
        demand(v["gain"] == 2 * v["wins"] - v["uses"], "invalid binary contrast")
    tests = {}
    for name in ("local", "dual", "short", *("use_" + m for m in BANKS[1:])):
        gaps = [(p["use_dual"] - p[name]) / p["n"] for p in people]
        resampled = np.random.default_rng(SEED + 1).choice(gaps, (10000, 15))
        ci = np.percentile(resampled.mean(axis=1), [2.5, 97.5])
        net = primary - counts[name]["hits"]
        passes = (
            bool(ci[0] > (0 if changing else -0.02))
            if name == "local"
            else (bool(ci[0] > 0) if changing and name != "dual" else net >= 0)
        )
        tests[name] = dict(
            mean=round(float(np.mean(gaps)), 12), ci95=ci.round(12).tolist(), net=net, passed=passes
        )
    del cell["people"]
    cell["tests"] = tests
    cell["relative"] = tests["local"]["passed"] and tests["dual"]["passed"]
    cell["specific"] = all(t["passed"] for t in tests.values())


def evaluate(har, donor, folder, workers):
    demand(digest(PROTOCOL) == PLAN and digest(REFERENCE) == SOURCE, "plan")
    old = json.loads(REFERENCE.read_bytes())
    demand(digest(donor) == old["trace"] and digest(har) == old["har"], "inputs")
    folder.mkdir(parents=True, exist_ok=False)
    work = list(assemble(har, donor))
    groups = {}
    path = folder / "events.jsonl"
    n = 0
    with (
        path.open("x", encoding="ascii", newline="\n") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for data, records in zip(work, pool.map(trial, work), strict=True):
            key, _, fixed, changed, _, _, who = data
            for row in records:
                k = f"{row['case']}/{key[0]}/{row['past']}/{row['world']}"
                collect(
                    groups.setdefault(k, {}), row, who, changed if row["world"] == "reversing" else fixed
                )
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                n += 1
            if n % 400 == 0:
                print("Replayed", n, flush=True)
    demand(n == 2400 and len(groups) == 40 and digest(PROTOCOL) == PLAN, "size")
    for key, cell in groups.items():
        score(cell, key.endswith("/reversing"))
    summary = {
        case: {
            gate: sum(v[gate] for k, v in groups.items() if k.startswith(case + "/"))
            for gate in ("relative", "specific")
        }
        for case in CASES
    }
    accepted = {
        gate: all(summary[case][gate] == 8 for case in CASES[:-1]) for gate in ("relative", "specific")
    }
    save(
        folder / "substitution.json",
        dict(
            protocol=PLAN,
            source=SOURCE,
            trace=digest(path),
            streams=n,
            groups=groups,
            summary=summary,
            accepted=accepted,
        ),
    )
    print("Eight cells per scenario", summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "donor", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.har, args.donor, args.out, args.workers)
