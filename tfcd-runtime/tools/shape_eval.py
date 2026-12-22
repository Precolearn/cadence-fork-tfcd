"""Exploratory local stroke direction veto, evaluated after the initial unknown-sign test."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from strokes_eval import PEOPLE, SHA, aggregate, demos, read, test_set, train

from tfcd.strokes import normalize
from tfcd.trace import ensure

THRESHOLD = 0.63


def tangents(x):
    forward = np.concatenate((x[1:], x[-1:]), axis=0)
    back = np.concatenate((x[:1], x[:-1]), axis=0)
    delta = forward - back
    return delta / np.maximum(1.0, np.linalg.norm(delta, axis=1, keepdims=True))


def score(book, rows):
    counts = Counter(n=0, answered=0, correct=0, veto_answered=0, veto_correct=0)
    for word, line in rows:
        counts["n"] += 1
        guess = book.match(line)
        if not guess.word:
            continue
        counts["answered"] += 1
        counts["correct"] += int(guess.word == word)
        z = normalize(line)
        closest = min(book.entries[guess.word], key=lambda c: np.sum((z - c.shape) ** 2))
        err = float(np.sqrt(np.mean(np.sum((tangents(z) - tangents(closest.shape)) ** 2, axis=1))))
        if err <= THRESHOLD:
            counts["veto_answered"] += 1
            counts["veto_correct"] += int(guess.word == word)
    return dict(counts)


def run(archive):
    source, people = read(archive)
    names = ["z" + chr(97 + i) for i in range(len(source))]
    mapping = dict(zip(names, source, strict=True))
    people = {who: {w: table[name] for w, name in mapping.items()} for who, table in people.items()}
    per = []
    for who, person in people.items():
        part = {}
        for n in (1, 3, 5):
            b = train(demos(person, names, n), names)
            part["teach" + str(n)] = score(b, test_set(person, names))
        group = train(
            (sample for other in PEOPLE if other != who for sample in demos(people[other], names, 1)),
            names,
        )
        part["other9"] = score(group, test_set(person, names, True))
        part["unknown"] = aggregate(
            [
                score(train(demos(person, old, 5), old), test_set(person, new))
                for old, new in ((names[:8], names[8:]), (names[8:], names[:8]))
            ]
        )
        per.append(part)
    totals = {k: aggregate([v[k] for v in per]) for k in per[0]}
    old = json.loads(Path("research/evidence/strokes.json").read_bytes())["totals"]
    for k in ("teach1", "teach3", "teach5", "other9"):
        ensure(
            all(totals[k][col] == old[k][col] for col in ("n", "correct", "answered")),
            "changed initial score",
        )
    u = totals["unknown"]
    ensure(u["answered"] == 502 and u["n"] == 4000, "baseline split")
    use = 4 * u["veto_answered"] <= 3 * u["answered"] and all(
        100 * (totals[k]["correct"] - totals[k]["veto_correct"]) <= 4 * totals[k]["n"]
        for k in ("teach5", "other9")
    )
    return dict(
        schema="tfcd.shape.v1",
        archive=SHA,
        protocol="research/STROKE_PROTOCOL.md",
        threshold=THRESHOLD,
        exploratory=True,
        adopt=use,
        totals=totals,
        people=per,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = run(args.archive)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(report["totals"], report["adopt"])
