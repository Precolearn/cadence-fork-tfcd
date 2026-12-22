"""One non-target demonstration, chosen by the learner or sampled uniformly."""

import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from atlas_eval import LABEL, explore, inspect

from tfcd.apparatus import STATES, Device, teacher
from tfcd.atlas import align, condition, corresponding, question
from tfcd.journal import initialize, journal
from tfcd.maps import freeze, thaw
from tfcd.trace import ensure


def run():
    rows = []
    summary = Counter(cases=STATES * 20, incomplete=0)
    hist = Counter()
    with tempfile.TemporaryDirectory() as td:
        for seed in range(200, 220):
            root = Path(td) / str(seed)
            initialize(root)
            a, b = Device(seed, 0, "symmetric"), Device(seed, 1, "symmetric")
            with journal(root) as store:
                first, _ = explore(store, a, seed, 0)
                if first:
                    freeze(store, first.graph, LABEL, first.prefix + first.steps)
            with journal(root) as store:
                second, _ = explore(store, b, seed, 1)
                if not first or not second:
                    summary["incomplete"] += STATES
                    continue
                source = thaw(store, LABEL)
            target = second.graph
            options = align(source, target)
            truth = inspect(source, a)
            right = inspect(target, b)
            ensure(len(options) > 1, "expected symmetric graphs")
            # Simulated teacher's answer for each possible question. Hidden from question().
            pairing = [
                target.locate(teacher(seed, "symmetric", x.astype(float) / 1000))
                for x in source.anchors[: len(source)]
            ]
            table = [condition(options, j, pairing[j]) for j in range(STATES)]
            rng = random.Random(seed + 8745121)
            counts = Counter()
            examples = []
            for goal in range(STATES):
                ensure(corresponding(options, goal) is None, "goal is unexpectedly unique")
                q = question(options, goal)
                others = [i for i in range(STATES) if i != goal]
                ensure(q in others, "cannot ask directly for the goal")
                sample = rng.choice(others)
                for i in others:
                    hist[len({m.states[goal] for m in table[i]})] += 1
                for mode, probe in (("active", q), ("uniform", sample)):
                    match = corresponding(table[probe], goal)
                    if match is None:
                        counts[mode + "_ambiguous"] += 1
                    else:
                        counts[mode + "_correct" if right[match] == truth[goal] else mode + "_wrong"] += 1
                examples.append([goal, q, sample, len(table[q]), len(table[sample])])
            summary.update(counts)
            rows.append(
                dict(seed=seed, counts=dict(counts), hypotheses=len(options), demonstrations=examples)
            )
    return dict(
        schema="tfcd.question.v1",
        protocol="research/ATLAS_PROTOCOL.md",
        totals=dict(summary),
        rows=rows,
        randomness="OS",
        all_other_answers_by_remaining_goals=dict(hist),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = run()
    with a.output.open("x") as f:
        json.dump(r, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    print(r["totals"], r["all_other_answers_by_remaining_goals"])
