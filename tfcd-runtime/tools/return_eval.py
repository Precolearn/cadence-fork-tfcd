"""Pair worlds until a possible return, with no policy access to the intervention time."""

import argparse
import json
from collections import Counter
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from reference_eval import trial
from scope_eval import score, simulate
from validity_eval import ROOT, har_bank, motion_bank
from validity_scores import compare

from tfcd.artifacts import digest, fixture

PROTOCOL = ROOT / "research/RETURN_PROTOCOL.md"
PLAN = "93f62a1451a1416be02737c54c799554d73d9c4d3ef18f5f0de46c74275c41a6"
SEED = 25122524
PAIRS = {"stay": "reverse", "stay_noise": "noisy", "stay_partial": "partial"}


def worlds(x, y, warm, a, b, noise):
    yield "fixed", y, y, []
    reverse = np.arange(len(y)) >= a
    partial = reverse & (x[:, 3] >= np.median(x[:warm, 3]))
    for later, prior in PAIRS.items():
        for kind, end in ((prior, b), (later, len(y))):
            effect = partial if prior == "partial" else reverse
            truth = y ^ (effect & (np.arange(len(y)) < end))
            seen = truth ^ noise if prior == "noisy" else truth
            yield kind, truth, seen, [a, b] if end == b else [a]
    yield "masked", y ^ reverse, y, [a]


def observe(model, x, z, w, warm):
    d = trial(model, x, z, w, warm, include_native=True)
    s = d["scoped"] = simulate(d["vote"], d["local"], d["forced"], d["history"], warm, z.tolist())
    d["strict"] = [
        d["local"][i] if i >= warm and not s["flag"][i] and not s["support"][i] else action
        for i, action in enumerate(s["action"])
    ]
    return d


def prefix(before, after, length):
    for k, values in before.items():
        if isinstance(values, dict):
            prefix(values, after[k], length)
        else:
            demand(values[:length] == after[k][:length], f"future changed {k}")


def samples(data, bank, models, swapped):
    x, labels, people, w = bank
    if data == "har":
        n, warm, left, right = 88, 16, (21, 35), (53, 71)
    else:
        n, warm, left, right = 144, 24, (32, 56), (88, 113)
    for i, p in enumerate(sorted(set(people.tolist()))):
        keep = people == p
        for rep in range(32):

            def rng(k, p=p, rep=rep):
                return np.random.default_rng(
                    [SEED + int(swapped), 1 if data == "motion" else 2, p, rep, k]
                )

            points, y, ids = hard.draw_balanced(x[keep], labels[keep], rng(0), n)
            cuts = rng(1)
            a, b = int(cuts.integers(*left)), int(cuts.integers(*right))
            traces = {}
            for kind, truth, z, changes in worlds(points, y, warm, a, b, rng(2).random(n) < 0.1):
                d = observe(models[i % 20], points, z, w, warm)
                if kind in PAIRS:
                    prefix(traces[PAIRS[kind]], d, b + 1)
                if kind == "masked":
                    prefix(traces["fixed"], d, n)
                traces[kind] = d
                yield dict(
                    data=data,
                    swapped=swapped,
                    person=p,
                    repeat=rep,
                    warm=warm,
                    pick=ids.tolist(),
                    world=kind,
                    changes=changes,
                    cuts=[a, b],
                    reported=z.tolist(),
                    truth=truth.tolist(),
                    **d,
                )


def detail(row, cell):
    y = np.array(row["truth"])
    s = row["scoped"]
    a, b = row["cuts"]
    start = row["warm"]
    columns = {k: np.array(row[k]) == y for k in ("candidate", "local", "native", "knn48", "strict")}
    columns["gate"] = np.array(s["action"]) == y
    ticks = [start, a, a + 8, b, b + 8, len(y)]
    for phase, lo, hi in zip(
        ("before", "first", "between", "next", "last"), ticks[:-1], ticks[1:], strict=True
    ):
        c = cell.setdefault("parts", {}).setdefault(phase, Counter())
        c.update(n=hi - lo, **{k: int(v[lo:hi].sum()) for k, v in columns.items()})
        c["both_wrong"] += int((~columns["candidate"][lo:hi] & ~columns["local"][lo:hi]).sum())
    per = cell.setdefault("after", {}).setdefault(str(row["person"]), Counter())
    per.update(n=len(y) - a, gate=int(columns["gate"][a:].sum()), local=int(columns["local"][a:].sum()))
    disagreements = cell.setdefault("disagreements", {})
    for i in range(start, len(y)):
        if row["candidate"][i] == row["local"][i]:
            continue
        key = f"{s['support'][i]}{s['flag'][i]}{row['use'][i]}"
        better = int(columns["candidate"][i])
        spent = s["use"][i]
        disagreements.setdefault(key, Counter()).update(
            n=1, shared=better, won=better * spent, lost=(1 - better) * spent
        )


def one_group(worlds, pair, seed):
    columns = []
    for world in pair:
        counts = worlds[world]["after"]
        columns.append(
            [
                (v["gate"] - v["local"]) / v["n"]
                for _, v in sorted(counts.items(), key=lambda x: int(x[0]))
            ]
        )
    d = np.mean(columns, axis=0)
    draws = np.random.default_rng(seed).choice(d, (10000, len(d))).mean(axis=1)
    bounds = np.percentile(draws, [2.5, 97.5]).tolist()
    return dict(mean=float(d.mean()), ci95=bounds, passed=bounds[0] > 0)


def evaluate(har, motion, out):
    demand(digest(PROTOCOL) == PLAN, "protocol")
    models, _, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    events = out / "events.jsonl"
    splits = {}
    n = ticks = 0
    with events.open("x", encoding="ascii", newline="\n") as f:
        for swapped in (False, True):
            groups = {}
            estimates = {}
            for data, bank in (
                ("motion", motion_bank(motion, swapped=swapped)),
                ("har", har_bank(har, swapped=swapped)[0]),
            ):
                group = groups.setdefault(data, {"shared": {}})["shared"]
                for row in samples(data, bank, models, swapped):
                    name = row["world"]
                    if name == "fixed":
                        fixed = row
                    cell = group.setdefault(name, {})
                    score(row, cell, fixed)
                    detail(row, cell)
                    n += 1
                    ticks += len(row["truth"])
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                estimates[data] = {
                    kind: one_group(group, pair, SEED + int(swapped) + 10)
                    for kind, pair in (
                        ("return", ("reverse", "noisy")),
                        ("permanent", ("stay", "stay_noise")),
                    )
                }
                print(data, swapped, n, estimates[data], flush=True)
            splits["swapped" if swapped else "primary"] = dict(
                groups=groups, estimates=estimates, **compare(groups, qualified=swapped, seed=SEED)
            )
    passed = {
        kind: all(d[kind]["passed"] for s in splits.values() for d in s["estimates"].values())
        for kind in ("return", "permanent")
    }
    demand(digest(PROTOCOL) == PLAN and n == 13824, "incomplete")
    save(
        out / "return.json",
        dict(
            protocol=PLAN,
            har=digest(har),
            motion=digest(motion),
            trace=digest(events),
            streams=n,
            ticks=ticks,
            splits=splits,
            conditions=passed,
            passed=all(passed.values()),
        ),
    )
    print("Revisiting and non-revisiting", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.out)
