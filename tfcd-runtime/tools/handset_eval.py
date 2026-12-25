"""External phone-based replication of the sit/stand comparison. No new runtime sensor."""

import argparse
import io
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from return_eval import PAIRS, detail, observe, prefix, worlds
from scope_eval import score
from validity_eval import ROOT
from validity_scores import within
from wrist_data import SHA, TYPE

from tfcd.artifacts import digest, fixture

PROTOCOL = ROOT / "research/HANDSET_PROTOCOL.md"
PLAN = "d16c815520f3f64f37f415925b07e8cfff9ae371eaee71938836ecb2c7f8e434"


def segment(blob, person):
    rows = np.loadtxt(io.BytesIO(blob.replace(b";", b"")), dtype=TYPE, delimiter=",", ndmin=1)
    demand(len(rows) > 0 and (rows["person"] == person).all(), "person mismatch")
    labels = rows["code"]
    cuts = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1]), len(labels)]
    acc = []
    y = []
    stats = Counter(person=person)
    for lo, hi in pairwise(cuts):
        code = labels[lo]
        if code not in (b"D", b"E"):
            continue
        count = int(hi - lo)
        delta = np.diff(rows["time"][lo:hi])
        blocks = rows["axis"][lo : hi - count % 50].reshape(-1, 50, 3) / 9.80665
        good = (np.abs(blocks) <= 16).all(axis=(1, 2))
        acc.extend(blocks[good])
        y.extend([int(code == b"E")] * int(good.sum()))
        stats.update(
            raw=count,
            tail=count % 50,
            rejected=int((~good).sum()),
            back=int((delta <= 0).sum()),
            gap=int((delta > 100000000).sum()),
            runs=1,
        )
    stats.update(sit=y.count(0), stand=y.count(1))
    demand(stats["raw"] == stats["tail"] + 50 * (stats["rejected"] + len(y)), "missing samples")
    return hard.har_features(acc), y, stats


def participants(path):
    demand(digest(path) == SHA, "wrong WISDM archive")
    values, labels, owners, quality = [], [], [], []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as z:
        for p in range(1600, 1651):
            x, y, stats = segment(z.read(f"wisdm-dataset/raw/phone/accel/data_{p}_accel_phone.txt"), p)
            quality.append(stats)
            values.extend(x)
            labels.extend(y)
            owners.extend([p] * len(y))
    raw = np.stack(values)
    people = np.asarray(owners)
    labels = np.asarray(labels)
    tr = people < 1630
    x, test, _, _ = hard.zscore(raw[tr], raw[~tr])
    return hard.finite_inputs(test), labels[~tr], people[~tr], hard.ridge_fit(x, labels[tr]), quality


def draw(data, bits, p, rep):
    def rng(k):
        return np.random.default_rng([25122526, 3, p, rep, k])

    if rep == 32:
        ids = np.sort(np.r_[np.flatnonzero(bits == 0)[:44], np.flatnonzero(bits == 1)[:44]])
        features, y = data[ids], bits[ids]
    else:
        features, y, ids = hard.draw_balanced(data, bits, rng(0), n=88)
    cuts = rng(1)
    return (
        features,
        y,
        ids,
        int(cuts.integers(21, 35)),
        int(cuts.integers(53, 71)),
        rng(2).random(88) < 0.1,
    )


def guard(data, z, warm):
    s = data["scoped"]
    return [
        data["local"][t]
        if t >= warm and s["support"][t] and data["candidate"][t - 3 : t] != z[t - 3 : t]
        else choice
        for t, choice in enumerate(s["action"])
    ]


def summarize(row, cell):
    detail(row, cell)
    y = np.array(row["truth"])
    main = np.asarray(row["scoped"]["action"]) == y
    guard = np.asarray(row["guard"]) == y
    cell.setdefault("contrast", Counter()).update(
        correct=int(guard[16:].sum()),
        rescued=int((guard & ~main)[16:].sum()),
        lost=int((~guard & main)[16:].sum()),
    )
    start = row["cuts"][0] if row["changes"] else 16
    by = cell.setdefault("people", {}).setdefault(str(row["person"]), Counter())
    by.update(n=len(y) - start, gate=int(main[start:].sum()), guard=int(guard[start:].sum()))
    for key in ("candidate", "local", "recent"):
        by[key] += int((np.asarray(row[key][start:]) == y[start:]).sum())


def report(g):
    tests = {}
    for k, names in (
        ("fixed", ["fixed"]),
        ("return", ["reverse", "noisy"]),
        ("permanent", ["stay", "stay_noise"]),
    ):
        for other in ("candidate", "local") if k == "fixed" else ("candidate", "local", "recent"):
            ds = []
            for name in names:
                people = g[name]["people"]
                demand(len(people) == 21, "participants")
                ds.append([(v["gate"] - v[other]) / v["n"] for v in people.values()])
            d = np.mean(ds, axis=0)
            interval = np.percentile(
                np.random.default_rng(25122536).choice(d, (10000, 21)).mean(axis=1), [2.5, 97.5]
            ).tolist()
            tests[k + "/" + other] = dict(
                mean=float(d.mean()), ci95=interval, passed=interval[0] > (-0.02 if k == "fixed" else 0)
            )
    f = g["fixed"]["events"]["alarm"] / g["fixed"]["all"]["n"]
    a = within(g["reverse"]["detect"])
    b = within(g["reverse"]["clear"])
    return dict(
        tests=tests,
        false_fraction=f,
        detect8=a,
        clear8=b,
        passed=f <= 0.02 and a >= 0.9 and b >= 0.9 and all(v["passed"] for v in tests.values()),
    )


def evaluate(archive, out):
    demand(digest(PROTOCOL) == PLAN, "wrong plan")
    x, labels, people, w, quality = participants(archive)
    models, _, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    events = out / "events.jsonl"
    groups = {"shuffled": {}, "ordered": {}}
    n = 0
    with events.open("x", encoding="ascii", newline="\n") as f:
        for i, p in enumerate(range(1630, 1651)):
            keep = people == p
            demand(min(np.bincount(labels[keep], minlength=2)) >= 44, "too few windows")
            for rep in range(33):
                cells = groups["ordered" if rep == 32 else "shuffled"]
                points, y, ids, a, b, noise = draw(x[keep], labels[keep], p, rep)
                traces = {}
                for name, truth, z, changes in worlds(points, y, 16, a, b, noise):
                    d = observe(models[i % 20], points, z, w, 16)
                    d["guard"] = guard(d, z.tolist(), 16)
                    if name in PAIRS:
                        prefix(traces[PAIRS[name]], d, b + 1)
                    if name == "masked":
                        prefix(traces["fixed"], d, 88)
                    traces[name] = d
                    row = dict(
                        person=p,
                        data="phone",
                        warm=16,
                        pick=ids.tolist(),
                        repeat=rep,
                        cuts=[a, b],
                        world=name,
                        changes=changes,
                        truth=truth.tolist(),
                        reported=z.tolist(),
                        **d,
                    )
                    if name == "fixed":
                        fixed = row
                    c = cells.setdefault(name, {})
                    score(row, c, fixed)
                    summarize(row, c)
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                    n += 1
            print(p, n, flush=True)
    stats = report(groups["shuffled"])
    demand(n == 5544 and digest(PROTOCOL) == PLAN, "incomplete")
    save(
        out / "handset.json",
        dict(
            protocol=PLAN,
            source=SHA,
            trace=digest(events),
            streams=n,
            ticks=88 * n,
            quality=quality,
            groups=groups,
            **stats,
        ),
    )
    print("External phone screen", stats["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    evaluate(args.archive, args.out)
