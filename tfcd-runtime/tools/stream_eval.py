"""Drive both public 25 Hz stream receivers from synchronized raw DSADS samples."""

import argparse
import hashlib
import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from field_eval import LABELS, SEEDS, SHA, episode

from tfcd.artifacts import digest
from tfcd.field import BATCH
from tfcd.field_stream import FieldStream
from tfcd.journal import initialize, journal
from tfcd.trace import ensure


def signals(z, person):
    data = np.empty((19 * 60, 125, 9))
    for j in range(19):
        for t in range(60):
            p = f"data/a{j + 1:02d}/p{person + 1}/s{t + 1:02d}.txt"
            raw = z.read(p)
            data[j * 60 + t] = np.loadtxt(
                io.BytesIO(raw), delimiter=",", usecols=[0, 1, 2, 9, 10, 11, 27, 28, 29]
            )
    return data


def observe(full, late, raw, k, count):
    base = k * 125
    for t, row in enumerate(raw.tolist()):
        example = {"at_ns": (base + t) * 40000000, "torso": row[:3], "arm": row[3:6], "leg": row[6:9]}
        a = full.accept(example)
        b = late.accept(example)
        if t != 124:
            ensure(a is None and b is None, "premature observation")
    ensure(a["event"] == b["event"] == "observation" and a["clip"] == b["clip"] == k + 1, "time mismatch")
    ensure(a["agreement"] == b["agreement"] and a["sha256"] == b["sha256"], "changed votes or memory")
    for site, result in b["observations"].items():
        ensure(result == a["observations"][site], "changed site output")
    ensure(a["feature_calls"] == 3 and not a["deferred"], "invalid comparison")
    count.update(
        dict(
            clips=1,
            full=a["feature_calls"],
            delayed=b["feature_calls"],
            skipped=int(b["deferred"]),
            completed=int(b.get("completed_arm_for_question", False)),
        )
    )
    ensure(("question" in a) == ("question" in b) == ((k + 1) % BATCH == 0), "question timing")
    if "question" in a:
        for key in ("clip", "gain"):
            ensure(a["question"][key] == b["question"][key], "changed inquiry")
    return a, b


def trial(z, p, d):
    x = signals(z, p)
    baseline = d / "baseline"
    lazy = d / "late"
    initialize(baseline)
    initialize(lazy)
    h = hashlib.sha256()
    train = Counter()
    test = Counter()
    n = 0
    previous = None
    for blocks, _, permutation, end in episode(p, SEEDS[0]):
        order = permutation
        with journal(baseline) as j, journal(lazy) as k:
            if previous:
                ensure(j.current.digest == k.current.digest == previous, "inconsistent resume")
            a = FieldStream(j, triple=True)
            b = FieldStream(k, triple=True, deferred=True)
            n = 0
            for ids in blocks:
                for idx in ids:
                    left, r = observe(a, b, x[idx], n, train)
                    n += 1
                chosen = left["question"]["clip"] - 1
                ensure(n - BATCH <= chosen < n, "question outside this block")
                selected = int(ids[chosen % BATCH])
                h.update(selected.to_bytes(2, "little"))
                word = LABELS[selected // 60]
                u = a.accept({"answer": left["question"]["token"], "word": word})
                v = b.accept({"answer": r["question"]["token"], "word": word})
                ensure(u == v and j.current.encode() == k.current.encode(), "teaching changed record")
            ensure(j.current.tick == end * 3, "wrong number of commits")
            previous = j.current.digest
    with journal(baseline) as j, journal(lazy) as k:
        ensure(previous == j.current.digest == k.current.digest, "final restart")
        a = FieldStream(j, triple=True)
        b = FieldStream(k, triple=True, deferred=True)
        correct = wrong = refused = 0
        targets = np.arange(19 * 60).reshape(19, 60)[order, 30:].ravel()
        for n, idx in enumerate(targets):
            left, r = observe(a, b, x[idx], n, test)
            word = left["agreement"]
            if word is None:
                refused += 1
            elif word == LABELS[idx // 60]:
                correct += 1
            else:
                wrong += 1
        ensure(
            j.current.digest == k.current.digest == previous,
            "an unlabeled observation trained the reader",
        )
    return dict(
        person=p + 1,
        training=dict(train),
        testing=dict(test),
        answers=dict(accepted=correct, wrong=wrong, refused=refused),
        questions=h.hexdigest(),
        journal=previous,
        lessons=57,
        resumed=3,
    )


def summary(rows):
    group = {}
    for name in ("training", "testing", "answers"):
        total = Counter()
        for item in rows:
            row = item[name]
            if name != "answers":
                ensure(
                    row["clips"] == 570
                    and row["full"] == 1710
                    and row["full"] - row["skipped"] + row["completed"] == row["delayed"],
                    "feature budget",
                )
            else:
                ensure(sum(row.values()) == 570, "answer count")
            total.update(row)
        group[name] = dict(total)
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsads", type=Path)
    parser.add_argument("agreement", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ensure(digest(args.dsads) == SHA, "source digest")
    reference = json.loads(args.agreement.read_bytes())
    rows = []
    with ZipFile(args.dsads) as z:
        for p in range(8):
            with tempfile.TemporaryDirectory() as name:
                r = trial(z, p, Path(name))
            earlier = next(t for t in reference["rows"] if t["person"] == p + 1 and t["seed"] == SEEDS[0])
            ensure(
                r["questions"] == earlier["questions"] and r["answers"] == earlier["same"]["two"],
                "offline vs streaming",
            )
            ensure(r["training"]["delayed"] == earlier["training"]["calls"], "feature count")
            rows.append(r)
            print(p + 1, r["answers"], flush=True)
    report = dict(
        schema="tfcd.stream.v1",
        dataset=SHA,
        period_ns=40000000,
        seed=SEEDS[0],
        real_time=False,
        rows=rows,
        totals=summary(rows),
    )
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
    print(report["totals"])


if __name__ == "__main__":
    main()
