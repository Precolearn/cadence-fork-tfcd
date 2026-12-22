"""Exploratory open-set decisions for the fixed, active sensor lessons."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from field_eval import LABELS, SEEDS, SHA, episode
from grounding_eval import load

from tfcd.field import BATCH, CHANNELS, MAX_DISTANCE, MIN_GAP, Lexicon, encode
from tfcd.trace import ensure

POLICIES = ("torso", "two", "three", "mean")


def answer(scores):
    d = np.sqrt(scores)
    i = d.argmin(axis=1)
    best = d[np.arange(len(i)), i]
    gap = np.partition(d, 1, axis=1)[:, 1] - best if d.shape[1] > 1 else np.full(len(i), np.inf)
    return np.where((best <= MAX_DISTANCE) & (gap >= MIN_GAP), i, -1)


def votes(book, x):
    scores = [book.squared(k, x[:, j]) for j, k in enumerate(CHANNELS)]
    a, b, c = map(answer, scores)
    two = np.where((a == b) | (a == c), a, np.where(b == c, b, -1))
    three = np.where((a == b) & (a == c), a, -1)
    need = a != c
    # Independent second execution actually omits the arm embedding from classification.
    delayed = a.copy()
    if np.any(need):
        leg = c[need]
        core = a[need]
        arm = answer(book.squared("arm", x[need, 1]))
        delayed[need] = np.where((arm == leg) | (arm == core), arm, -1)
    ensure(np.array_equal(two, delayed), "late read changed a decision")
    return dict(torso=a, two=two, three=three, mean=answer(sum(scores) / 3)), need


def test(book, data, classes):
    labels = np.array([LABELS.index(w) for w in book.names] + [-1])
    items = data[classes, 30:].reshape(-1, 3, data.shape[-1])
    truth = np.repeat(classes, 30)
    choices, need = votes(book, items)
    report = dict(n=len(truth), late=int(need.sum()))
    for k, result in choices.items():
        same = labels[result] == truth
        report[k] = dict(
            accepted=int(same.sum()),
            wrong=int((~same & (result >= 0)).sum()),
            refused=int((result < 0).sum()),
        )
    return report


def trial(x, p, s):
    book = Lexicon()
    rows = x[p].reshape(-1, 3, x.shape[-1])
    h = hashlib.sha256()
    stages = []
    calls = 0
    inputs = 0
    extra = 0
    for blocks, _, order, end in episode(p, s):
        for ids in blocks:
            batch = rows[ids]
            i = book.select(batch[:, 0]).index
            if not book.names:
                need = np.zeros(BATCH, dtype=bool)
            else:
                _, need = votes(book, batch)
            inputs += BATCH
            calls += int(need.sum()) + 2 * BATCH + int(not need[i])
            extra += int(not need[i])
            sel = int(ids[i])
            h.update(sel.to_bytes(2, "little"))
            book.teach(LABELS[sel // 60], batch[i])
        book = Lexicon.restore(book.pack())
        stages.append(
            dict(
                known=end,
                old=test(book, x[p], order[:6]),
                future=test(book, x[p], order[end:]) if end != 19 else None,
            )
        )
    return dict(
        person=p + 1,
        seed=s,
        questions=h.hexdigest(),
        stages=stages,
        training=dict(n=inputs, calls=calls, extra=extra),
        same=test(book, x[p], order),
        other=test(book, x[(p + 1) % 8], order),
    )


def summary(rows):
    def combine(items):
        n = sum(r["n"] for r in items)
        out = {"n": n, "late": sum(r["late"] for r in items)}
        for policy in POLICIES:
            counts = Counter()
            for v in items:
                c = v[policy]
                ensure(sum(c.values()) == v["n"] and min(c.values()) >= 0, "invalid decisions")
                counts.update(c)
            out[policy] = dict(counts)
        return out

    training = Counter()
    for r in rows:
        ensure(
            r["training"]["n"] == 570 and 1140 <= r["training"]["calls"] <= 1710, "bad training budget"
        )
        training.update(r["training"])
    agg = dict(
        training=dict(training),
        same=combine([v["same"] for v in rows]),
        other=combine([v["other"] for v in rows]),
        old=[combine([v["stages"][j]["old"] for v in rows]) for j in range(3)],
        future=[combine([v["stages"][j]["future"] for v in rows]) for j in range(2)],
    )
    a, b = agg["same"]["torso"], agg["same"]["two"]
    eligible = (
        all(d["two"]["wrong"] < d["torso"]["wrong"] for d in agg["future"])
        and b["accepted"] * (a["accepted"] + a["wrong"]) > a["accepted"] * (b["accepted"] + b["wrong"])
        and 4 * (b["accepted"] + b["wrong"]) >= 3 * agg["same"]["n"]
    )
    agg["eligible"] = eligible
    return agg


def study(x):
    rows = [trial(x, p, s) for p in range(8) for s in SEEDS]
    return dict(
        dataset=SHA,
        protocol="AGREEMENT_PROTOCOL.md",
        schema="tfcd.agreement.v1",
        rows=rows,
        totals=summary(rows),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dsads", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = study(encode(load(args.dsads)[0]))
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(report["totals"]["same"])
    print(report["totals"]["eligible"])


if __name__ == "__main__":
    main()
