"""Attempt to refute inferred preferences with transformations under the same question budget."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import challenge_eval as ch
import compare_eval as ce
import numpy as np

from tfcd.artifacts import digest
from tfcd.challenges import exercises, signature, transformation
from tfcd.trace import ensure

PROTOCOL = ce.ROOT / "research/CONTRAST_PROTOCOL.md"
PREV = ce.ROOT / "research/evidence/challenge.json"
STRATEGIES = ("uniform", "challenge", "contrast")
CASES = {**ch.CASES, "unfamiliar": (0, 0, range(76, 92))}


def unknown(v):
    x = list(v)
    n = len(x)
    ensure(n == 25, "unknown teacher window size")
    m = sorted(x)[12]
    s = sum(x)
    d = [b - a for a, b in itertools.pairwise(x)]
    return (
        m,
        len(set(x)),
        x.count(max(x)),
        sum(n * a > s for a in x),
        sum(a > 0 for a in d),
        sum(a != 0 for a in d),
        sum(d[j - 1] > 0 > d[j] for j in range(1, n - 1)),
        sum(d[j - 1] * d[j] < 0 for j in range(1, n - 1)),
        sum(x[-3:]),
        sum(x[:3]),
        sum(x[8:17]),
        sum(x[::2]) - sum(x[1::2]),
        sum(abs(a - m) for a in x),
        n * sum(a * a for a in x) - s * s,
        sum(abs(x[j] - x[j - 2]) for j in range(2, n)),
        max(abs((n - 1) * (a - x[0]) - j * (x[-1] - x[0])) for j, a in enumerate(x)),
    )


def held(pairs):
    return np.asarray(
        [
            [
                (1 if a > b else 2 if a < b else 0)
                for a, b in zip(unknown(p.left), unknown(p.right), strict=True)
            ]
            for p in pairs
        ],
        dtype=np.uint8,
    )


def reference_table(pairs):
    return np.column_stack((ch.report(pairs), held(pairs)))


def check_old(doc, before):
    usage = {}
    for person, (history, previous) in enumerate(zip(doc["log"], before["log"], strict=True), 1):
        for condition, entries in history.items():
            counts = usage.setdefault(condition, Counter())
            if condition in ch.CASES:
                for row, past in zip(entries, previous[condition], strict=True):
                    ensure(row[:5] == [past[0], *past[3:]], "old question order or answers changed")
            for position, row in enumerate(entries):
                old, new = row[3], row[5]
                ensure(old[:5] == new[:5], "unexpected early divergence")
                for k, index in enumerate(new):
                    kind = transformation(index)
                    if kind:
                        ensure(k >= 5, "unexpected early transformation")
                        counts[kind] += 1
                if condition == "new" and person in (6, 7) and position == 3:
                    ensure(int(row[4], 16) == 1 << 9, "missing previously observed error")
    for key in before["totals"]:
        if key.endswith("-relax"):
            continue
        ensure(
            doc["totals"][key] == before["totals"][key] and doc["words"][key] == before["words"][key],
            "prior results changed",
        )
        for p in doc["people"]:
            ensure(doc["people"][p][key] == before["people"][p][key], "different baseline participant")
    return usage


def transitions(prior, old, doc):
    raw, _ = ce.labels(prior["inputs"])
    devices = np.vstack([np.column_stack((v, old["additional"][k])) for k, v in raw.items()])
    matrix = np.zeros((3, 3), dtype=np.int64)
    for p in (6, 7):
        row = doc["log"][p - 1]["new"][3]

        def codes(bits):
            answers = ce.answers(devices, ce.Belief(0, int(bits, 16)))
            return np.where(answers == 3, 2, np.where(answers == devices[:, 71], 0, 1))

        np.add.at(matrix, (codes(row[4]), codes(row[6])), 1)
    ensure(matrix.sum() == 200 and matrix[1].sum() == 82, "missing original disagreements")
    return matrix.tolist()


def solve(prior, old, new, actual=None):
    ensure(set(new) == set(old["additional"]) == set(ce.PLANTS), "incomplete apparatus")
    extra = {k: np.column_stack((old["additional"][k], new[k])) for k in ce.PLANTS}
    doc = ch.solve(
        prior,
        extra,
        actual,
        cases=CASES,
        strategies=STRATEGIES,
        reference_table=reference_table,
        width=24,
    )
    usage = check_old(doc, old["results"])
    return dict(**doc, transforms=usage, known=transitions(prior, old, doc))


def header():
    return dict(
        schema="tfcd.contrast.v1",
        protocol=digest(PROTOCOL),
        earlier=digest(PREV),
        pool=signature(True),
        count=len(exercises()),
        physical_authority=False,
    )


def audit(doc, prior, old):
    ensure(doc["header"] == header(), "changed protocol or question generator")
    ensure(solve(prior, old, doc["held"]) == doc["results"], "could not replay counterexamples")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--compare", type=Path, default=ch.PREVIOUS)
    p.add_argument("--challenge", type=Path, default=PREV)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ensure(
        digest(args.compare) == digest(ch.PREVIOUS) and digest(args.challenge) == digest(PREV),
        "different prior",
    )
    dsads = args.data / "dsads-uci.zip"
    ensure(digest(dsads) == ce.SHA, "different sensors")
    prior = json.loads(args.compare.read_bytes())
    old = json.loads(args.challenge.read_bytes())
    actual = dict(ce.inputs(dsads, args.data))
    ensure(
        json.loads(json.dumps(actual.pop("data"))) == prior["inputs"]
        and ch.additions(prior, actual) == old["additional"],
        "unexpected raw source",
    )
    new = {k: held(actual[k]).tolist() for k in ce.PLANTS}
    results = solve(prior, old, new, actual)
    for k, counts in results["totals"].items():
        print(
            k,
            *[
                counts[f]
                for f in (
                    "questions",
                    "identified",
                    "unique_wrong",
                    "empty",
                    "uncertain",
                    "devices_right",
                    "devices_wrong",
                    "devices_silent",
                    "leg_right",
                    "leg_wrong",
                    "leg_silent",
                )
            ],
            flush=True,
        )
    print(results["known"], flush=True)
    report = dict(header=header(), held=new, results=results)
    audit(report, prior, old)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
