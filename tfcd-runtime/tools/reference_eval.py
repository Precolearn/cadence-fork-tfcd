"""Evaluate a three-outcome comparison and frozen personal reference in isolation."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import har_eval
import hard_eval as hard
import numpy as np
import pocket_eval
from fault_eval import demand, save
from reference_policy import observe_history, route
from validity_eval import har_bank, motion_bank, play, schedule
from validity_scores import compare, delays, within

from tfcd.artifacts import digest, fixture

PROTOCOL = Path(__file__).resolve().parents[1] / "research/REFERENCE_PROTOCOL.md"
PLAN = "b34ab533354883c9b23dfe684b29d6b070812d3247228696d182c182e83381dd"
SEED = 25122504


def every_other(y):
    return np.sort(np.concatenate([np.flatnonzero(y == k)[::2] for k in (0, 1)]))


def disjoint(path, swapped):
    part = "train" if swapped else "test"
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        points, bits, _ = har_eval.load(z, part)
        with z.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as f:
            people = np.loadtxt(f, dtype=int)
    for p in np.unique(people):
        mask = (people == p) & np.isin(bits, [3, 4])
        kept = points[mask][every_other(bits[mask] - 3)]
        left = {x[:64].tobytes() for x in kept}
        right = {x[64:].tobytes() for x in kept}
        demand(not (left & right), "residual HAR overlap")


def trial(model, x, z, weights, warm, *, include_native=False):
    traces = play(model, x, z, weights)
    histories = traces.pop("histories")
    h = histories["shared"]
    if include_native:
        traces["native"] = histories["native"]["vote"]
    candidate = np.where(traces["forced"], traces["local"], h["vote"]).tolist()
    reference, alert = observe_history(x, z, warm)
    results = route(candidate, traces["local"], traces["forced"], z)
    return dict(
        **traces,
        vote=h["vote"],
        alarm=h["alarm"],
        original=h["gate"],
        candidate=candidate,
        history=reference.tolist(),
        warning=alert.tolist(),
        inverted=(reference ^ alert).tolist(),
        **results,
    )


def samples(data, bank, models, swapped, thin, *, base_seed=SEED, repeats=8, outside=False):
    x, bits, people, weights = bank
    if thin:
        n, warm, ranges = 40, 12, ((14, 18), (26, 31))
    elif data == "har":
        n, warm, ranges = 88, 16, ((21, 35), (53, 71))
    else:
        n, warm, ranges = 144, 24, ((32, 56), (88, 113))
    seed = base_seed + int(swapped) + 2 * int(thin)
    for index, p in enumerate(sorted(set(people.tolist()))):
        pool = np.flatnonzero(people == p)
        if thin:
            pool = pool[every_other(bits[pool])]
        for rep in range(repeats):

            def rng(k, p=p, rep=rep):
                return np.random.default_rng([seed, 1 if data == "motion" else 2, p, rep, k])

            features, labels, ids = hard.draw_balanced(x[pool], bits[pool], rng(0), n)
            fixed = None
            for world, y, z, cuts in schedule(features, labels, warm, rng, extra=True, ranges=ranges):
                trace = trial(models[index % len(models)], features, z, weights, warm)
                if world == "fixed":
                    fixed = trace
                if world == "masked":
                    demand(trace == fixed, "unexpected hidden label access")
                yield dict(
                    data=data,
                    world=world,
                    person=p,
                    repeat=rep,
                    warm=warm,
                    pick=ids.tolist(),
                    truth=y.tolist(),
                    reported=z.tolist(),
                    changes=cuts,
                    **trace,
                )
                if outside and world == "reverse":
                    lo, hi = cuts
                    shifted = labels.copy()
                    conflict = np.asarray(trace["vote"]) != np.asarray(trace["history"])
                    shifted[lo:hi] ^= conflict[lo:hi]
                    yield dict(
                        data=data,
                        world="outside",
                        person=p,
                        repeat=rep,
                        warm=warm,
                        pick=ids.tolist(),
                        truth=shifted.tolist(),
                        reported=shifted.tolist(),
                        changes=cuts,
                        **trial(models[index % len(models)], features, shifted, weights, warm),
                    )


def score(row, cell):
    truth = np.array(row["truth"])
    t = np.arange(len(truth))
    start, end = (row["changes"] + [len(t)] * 2)[:2]
    use = t >= row["warm"]
    columns = (
        "candidate",
        "local",
        "gate",
        "original",
        "knn48",
        "recent",
        "lag1",
        "lag2",
        "lag4",
        "lag5",
        "discount",
        "history",
        "inverted",
    )
    correct = {k: np.asarray(row[k]) == truth for k in columns}
    for key, mask in (
        ("all", use),
        ("onset8", (t >= start) & (t < start + 8)),
        ("return8", (t >= end) & (t < end + 8)),
    ):
        cell.setdefault(key, Counter()).update(
            n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in correct.items()}
        )
    if row["world"] in {"fixed", "reverse", "noisy"}:
        cell.setdefault("by_person", {}).setdefault(str(row["person"]), Counter()).update(
            n=int(use.sum()),
            **{k: int(correct[k][use].sum()) for k in ("candidate", "local", "gate", "recent")},
        )
    c, h, g = correct["candidate"], correct["local"], correct["gate"]
    a, w, s = map(lambda k: np.asarray(row[k], dtype=bool), ("alarm", "warning", "use"))
    active = (t >= start) & (t < end) & w
    events = dict(
        alarm=a,
        warning=w,
        shared=s,
        both_wrong=~c & ~h,
        disagree=c != h,
        adopt=s & (c != h),
        saved_vs_local=g & ~h,
        lost_vs_local=~g & h,
        saved_vs_shared=g & ~c,
        lost_vs_shared=~g & c,
        flagged_middle=active,
        shared_right_in_middle=active & c,
    )
    cell.setdefault("events", Counter()).update({k: int(v[use].sum()) for k, v in events.items()})
    for flags, on, off in ((a, "detect", "clear"), (w, "warn", "reset")):
        delays(cell, row, on, flags, 1, 0)
        delays(cell, row, off, flags, 0, 1)


def monitor(group):
    fixed, reverse = group["shared"]["fixed"], group["shared"]["reverse"]
    false = fixed["events"]["warning"] / fixed["all"]["n"]
    on, off = within(reverse["warn"]), within(reverse["reset"])
    return {
        "false_fraction": false,
        "detect8": on,
        "clear8": off,
        "pass": false <= 0.02 and min(on, off) >= 0.90,
    }


def evaluate(har, motion, output):
    demand(digest(PROTOCOL) == PLAN, "locked plan mismatch")
    models, _, _ = fixture()
    output.mkdir(parents=True, exist_ok=False)
    events = output / "events.jsonl"
    splits = {}
    streams = ticks = 0
    with events.open("x", encoding="ascii", newline="\n") as f:
        for swapped in (False, True):
            banks = dict(
                motion=motion_bank(motion, swapped=swapped), har=har_bank(har, swapped=swapped)[0]
            )
            disjoint(har, swapped)
            groups = {}
            for data, thin in (("motion", False), ("har", False), ("har", True)):
                key = "sparse" if thin else data
                worlds = groups.setdefault(key, {"shared": {}})["shared"]
                for row in samples(data, banks[data], models, swapped, thin):
                    streams += 1
                    ticks += len(row["truth"])
                    print(
                        json.dumps(
                            dict(swapped=swapped, thin=thin, **row), sort_keys=True, separators=(",", ":")
                        ),
                        file=f,
                    )
                    score(row, worlds.setdefault(row["world"], {}))
            result = compare(groups, qualified=swapped, seed=SEED)
            historical = {k: monitor(v) for k, v in groups.items()}
            splits["swapped" if swapped else "primary"] = dict(
                groups=groups,
                **result,
                history_sensors=historical,
                accuracy_pass=all(r["pass"] for r in result["tests"]),
            )
    demand(digest(PROTOCOL) == PLAN, "protocol changed")
    summary = dict(
        protocol=PLAN,
        trace=digest(events),
        har=har_eval.SHA,
        motion=pocket_eval.SHA,
        streams=streams,
        ticks=ticks,
        splits=splits,
        accuracy_pass=all(r["accuracy_pass"] for r in splits.values()),
        history_pass=all(
            r["history_sensors"][k]["pass"] for r in splits.values() for k in ("motion", "har")
        ),
        shared_pass=all(s["pass"] for r in splits.values() for s in r["sensors"].values()),
    )
    save(output / "reference.json", summary)
    print(streams, ticks, {k: v for k, v in summary.items() if k.endswith("_pass")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.output)
