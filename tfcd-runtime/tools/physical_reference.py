"""Measure dependence between actual HAR sensors and transfer between MotionSense recordings."""

import argparse
import io
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import har_eval
import hard_eval
import numpy as np
import pocket_eval
from fault_eval import demand, save
from reference_eval import disjoint, every_other, monitor, score, trial
from validity_eval import motion_bank

from tfcd.artifacts import digest, fixture

PLAN = "2f02353cf612ad50be1e8e1493662ccc82b3b6e997a7b74e723714be016c0080"
PROTOCOL = Path(__file__).resolve().parents[1] / "research/PHYSICAL_REFERENCE_PROTOCOL.md"
VIEWS = ("gyro", "gravity", "body")


def load_har(z, part):
    def table(name):
        with z.open(f"UCI HAR Dataset/{part}/{name}_{part}.txt") as f:
            return np.loadtxt(f)

    y = table("y").astype(int) - 4
    ps = table("subject").astype(int)
    rows = []
    for p in sorted(set(ps)):
        pool = np.flatnonzero((ps == p) & np.isin(y, (0, 1)))
        rows.extend(pool[every_other(y[pool])])

    def signals(kind):
        return np.stack([table(f"Inertial Signals/{kind}_{a}")[rows] for a in "xyz"], axis=2)

    body = signals("body_acc")
    gravity = signals("total_acc") - body

    def features(v):
        return np.column_stack([v.mean(axis=1), v.std(axis=1)])

    return (
        ps[rows],
        y[rows],
        dict(gyro=features(signals("body_gyro")), gravity=features(gravity), body=features(body)),
    )


def counts(y, votes, mask):
    n = int(mask.sum())
    errors = {k: v[mask] != y[mask] for k, v in votes.items()}
    correct = {k: int((~bad).sum()) for k, bad in errors.items()}
    demand(n > 0, "no examples")
    joint = {}
    for a, b in combinations(VIEWS, 2):
        count = int((errors[a] & errors[b]).sum())
        joint[a + "_" + b] = dict(
            wrong=count, excess=count / n - float(errors[a].mean() * errors[b].mean())
        )
    return dict(n=n, correct=correct, opposite={k: n - v for k, v in correct.items()}, joint=joint)


def har_comparison(path):
    for swap in (False, True):
        disjoint(path, swap)
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        train = load_har(z, "train")
        test = load_har(z, "test")
    people = []
    truth = []
    values = {k: [] for k in VIEWS}
    for (known, labels, features), (ps, y, inputs) in ((train, test), (test, train)):
        demand(not set(known) & set(ps), "participant leakage")
        people.extend(ps)
        truth.extend(y)
        for k in VIEWS:
            mu, scale = features[k].mean(0), features[k].std(0)
            w = hard_eval.ridge_fit((features[k] - mu) / scale, labels, lam=1.0)
            values[k].extend(hard_eval.ridge_pred(w, (inputs[k] - mu) / scale))
    values["majority"] = np.sum(list(values.values()), axis=0) >= 2
    votes = {k: np.asarray(v, dtype=int) for k, v in values.items()}
    ps, y = np.asarray(people), np.asarray(truth)
    subsets = {"original": np.isin(ps, test[0]), "swapped": np.isin(ps, train[0]), "all": ps > 0}
    subsets.update({str(p): ps == p for p in np.unique(ps)})
    scores = {
        k: {
            tag: counts(y, votes, m)
            for tag, m in (("all", idx), ("sit", idx & (y == 0)), ("stand", idx & (y == 1)))
        }
        for k, idx in subsets.items()
    }
    passes = {
        k: all(100 * (v["all"]["n"] - v["all"]["correct"][k]) <= v["all"]["n"] for v in scores.values())
        for k in votes
    }
    return dict(counts=scores, under_one_percent=passes)


def motion_trials(archive):
    with ZipFile(archive) as z:
        sizes = {}
        for (p, k, tr), path in pocket_eval.files(z).items():
            if k in (3, 4):
                sizes[p, tr] = len(pocket_eval.accel(z, path)) // 128
        return sizes


def mix(y, p, sizes, later):
    rng = np.random.default_rng([25122513, p])
    out = []
    for base, n in ((0, 12), (12, 15)):
        order = np.repeat([0, 1], n)
        rng.shuffle(order)
        indices = {}
        for k in (0, 1):
            ids = np.flatnonzero(y == k)
            size = sizes[p, k + 5]
            demand(
                size >= 27 and len(ids) == size + sizes[p, k + 13] and len(ids) >= size + 15,
                "record lengths",
            )
            offset = size if later and base else base
            indices[k] = iter(ids[offset : offset + n])
        out.extend(next(indices[k]) for k in order)
    return np.asarray(out)


def evaluate(har, motion, out):
    demand(
        digest(har) == har_eval.SHA and digest(motion) == pocket_eval.SHA and digest(PROTOCOL) == PLAN,
        "source",
    )
    out.mkdir(parents=True, exist_ok=False)
    sensors = har_comparison(har)
    models, _, _ = fixture()
    sizes = motion_trials(motion)
    events = out / "events.jsonl"
    groups = {}
    with events.open("x", encoding="ascii", newline="\n") as f:
        for swapped in (False, True):
            x, y, ps, w = motion_bank(motion, swapped=swapped)
            for index, p in enumerate(sorted(set(ps.tolist()))):
                for study in ("within", "across"):
                    ids = mix(y[ps == p], p, sizes, study == "across")
                    points = x[ps == p][ids]
                    fixed = y[ps == p][ids]
                    reverse = fixed.copy()
                    reverse[29:43] ^= 1
                    group = groups.setdefault(study, {"shared": {}})["shared"]
                    baseline = None
                    for name in ("fixed", "reverse", "masked"):
                        reported = reverse if name == "reverse" else fixed
                        truth = fixed if name == "fixed" else reverse
                        data = trial(models[index], points, reported, w, 24)
                        if name == "fixed":
                            baseline = data
                        if name == "masked":
                            demand(data == baseline, "hidden intervention leaked")
                        row = dict(
                            person=p,
                            study=study,
                            pick=ids.tolist(),
                            world=name,
                            warm=24,
                            reported=reported.tolist(),
                            truth=truth.tolist(),
                            changes=[] if name == "fixed" else [29, 43],
                            **data,
                        )
                        print(json.dumps(row, separators=(",", ":"), sort_keys=True), file=f)
                        score(row, group.setdefault(name, {}))
    alerts = {k: monitor(v) for k, v in groups.items()}
    demand(digest(PROTOCOL) == PLAN, "protocol changed")
    save(
        out / "physical-reference.json",
        dict(
            har=har_eval.SHA,
            motion=pocket_eval.SHA,
            protocol=PLAN,
            trace=digest(events),
            sensors=sensors,
            groups=groups,
            history=alerts,
        ),
    )
    print(sensors["under_one_percent"], alerts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("motion", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    evaluate(args.har, args.motion, args.output)
