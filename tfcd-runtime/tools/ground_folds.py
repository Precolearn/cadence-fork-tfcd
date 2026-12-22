"""Rotated subject assignments, broken synchrony and score-gap computation controls."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from grounding_eval import SHA, load, split

from tfcd.grounding import LIMIT, SENSORS, WEIGHTS, Grounded, teach, transfer
from tfcd.trace import ensure


def accounting(scores, y, *, adaptive):
    scores = np.asarray(scores)
    total = np.zeros_like(scores[0])
    spent = np.zeros(len(y), int)
    pending = np.ones(len(y), bool)
    for value in scores:
        total[pending] += value[pending]
        spent[pending] += 1
        sorted_scores = np.sort(total, axis=1)
        if adaptive:
            pending &= (sorted_scores[:, -1] - sorted_scores[:, -2]) < LIMIT * spent
    logits = total / spent[:, None]
    z = np.sort(logits, axis=1)
    answered = z[:, -1] - z[:, -2] >= LIMIT
    hits = logits.argmax(1) == y
    return dict(
        correct=int(hits.sum()),
        answered=int(answered.sum()),
        accepted_correct=int(hits[answered].sum()),
        features=int(spent.sum()),
        n=len(y),
    )


def evaluate(raw, shift):
    order = np.roll(np.arange(8), -shift)
    x = raw[order]
    a, words, _ = split(x, 0, 3, 310)
    paired, _, _ = split(x, 3, 6, 311)
    test, references, who = split(x, 6, 8, 312)
    names, teacher = teach(a[:, 0], words)
    targets = np.array([names.index(w) for w in references])
    readers = {"torso": teacher}
    single = {}
    scores = {}
    for i, k in enumerate(SENSORS):
        if i:
            readers[k] = transfer(teacher, paired[:, 0], paired[:, i])
        learned = readers[k].scores(test[:, i])
        scores[k] = learned
        direct = teacher.scores(test[:, i])
        people = {}
        for r in (7, 8):
            mask = who == r
            people[str(order[r - 1] + 1)] = dict(
                learned=int((learned[mask].argmax(1) == targets[mask]).sum()),
                direct=int((direct[mask].argmax(1) == targets[mask]).sum()),
                n=int(mask.sum()),
            )
        control = []
        if i:
            for seed in range(313, 323):
                shuffled = np.random.default_rng(seed).permutation(len(paired))
                wrong = transfer(teacher, paired[shuffled, 0], paired[:, i])
                control.append(int((wrong.scores(test[:, i]).argmax(1) == targets).sum()))
        single[k] = dict(
            learned=accounting([learned], targets, adaptive=False),
            direct=int((direct.argmax(1) == targets).sum()),
            shuffled_correct=control,
            people=people,
        )
    encoded = Grounded(names, readers).pack()
    if shift == 0:
        ensure(hashlib.sha256(encoded).hexdigest() == WEIGHTS, "primary model changed")
    autos = {
        "-".join(keys): accounting([scores[k] for k in keys], targets, adaptive=True)
        for keys in itertools.permutations(SENSORS)
    }
    return dict(
        order=(order + 1).tolist(),
        single=single,
        full=accounting(list(scores.values()), targets, adaptive=False),
        orders=autos,
        model_sha256=hashlib.sha256(encoded).hexdigest(),
    )


def totals(group):
    return {k: sum(v[k] for v in group) for k in group[0]}


def run(path):
    raw, _ = load(path)
    results = [evaluate(raw, shift) for shift in (0, 2, 4, 6)]
    single = {}
    for k in SENSORS:
        group = [v["single"][k] for v in results]
        per = {j: d for v in group for j, d in v["people"].items()}
        ensure(len(per) == 8 and sum(d["n"] for d in per.values()) == 9120, "subject coverage")
        single[k] = dict(
            learned=totals([v["learned"] for v in group]),
            direct=sum(v["direct"] for v in group),
            improved_subjects=sum(int(d["learned"] > d["direct"]) for d in per.values()),
            shuffled=[
                sum(column) for column in zip(*(r["shuffled_correct"] for r in group), strict=True)
            ],
        )
    summary = dict(
        single=single,
        full=totals([v["full"] for v in results]),
        orders={k: totals([v["orders"][k] for v in results]) for k in results[0]["orders"]},
    )
    return dict(
        schema="tfcd.folds.v1",
        source=SHA,
        protocol="research/GROUNDING_PROTOCOL.md",
        exploratory=True,
        default_order="torso-arm-leg",
        summary=summary,
        folds=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run(a.archive)
    with a.output.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print(json.dumps(result["summary"]))
