"""Score full cohorts and the two historical strata without selecting new denominators."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from paired_shift_eval import INPUT, PLAN, RULES, WORLDS, null, route, verify

FIELDS = [
    "n",
    "opportunities",
    "undecided",
    "local_vote",
    "shared_vote",
    "changed",
    "help",
    "harm",
    "right",
    "knn",
    "source",
    "old_n",
    "old_right",
    "old_changes",
    "old_hits",
    "breaches",
    "worst",
]
TARGETS = ("fixed", "reverse", "stay_partial")
HISTORY = {"reverse": [6641, 6601], "stay_partial": [2519, 380]}
CELLS = ("first", "second")


def play(r):
    w = r["warm"]
    c, h, f, z = [r[k][w:] for k in ("candidate", "local", "forced", "reported")]
    return route(c, h, f, z, r["route"]["state"][w:], r["route"]["use"][w:])


def evaluate(r, stamp):
    w = r["warm"]
    y = r["truth"][w:]
    c, h, knn, version = [r[k][w:] for k in ("candidate", "local", "knn48", "native")]
    n = len(y)
    positions = []
    answers = []
    for t, signals, raw, safe in play(r):
        positions.append(t)
        answers.append((*signals, *raw, *safe))
    seen = np.asarray(answers, "i1").reshape(-1, 3, len(RULES))
    stamp.update(bytes([len(positions), *positions]))
    stamp.update(seen.tobytes())
    h_ok = sum(x == target for x, target in zip(h, y, strict=True))
    totals = np.zeros((2, len(RULES), len(FIELDS)), int)
    totals[:, :, 0] = n
    totals[:, :, 1] = len(positions)
    totals[:, :, 8] = h_ok
    totals[:, :, 9] = sum(x == target for x, target in zip(knn, y, strict=True))
    totals[:, :, 10] = sum(x == target for x, target in zip(version, y, strict=True))
    delays = []
    if len(positions):
        signs = seen[:, 0, :]
        for i, v in enumerate((0, -1, 1), 2):
            totals[:, :, i] = (signs == v).sum(0)
        options = seen[:, 1:, :]
        correct = np.array([c[t] == y[t] for t in positions])[:, None, None]
        subset = np.array([r["route"]["state"][t + w] == 2 for t in positions]) & (signs[:, 1] == 1)
        demand(
            all(
                bool(r["route"]["use"][t + w]) == bool(v)
                for t, v in zip(positions, options[:, 0, 1], strict=True)
            ),
            "witness",
        )
        wins = options * correct
        changes = options.sum(0)
        difference = 2 * wins - options
        gains = difference.cumsum(0)
        totals[:, :, 5] = changes
        totals[:, :, 6] = wins.sum(0)
        totals[:, :, 7] = changes - wins.sum(0)
        totals[:, :, 8] += gains[-1]
        totals[:, :, 11] = subset.sum()
        totals[:, :, 12] = ((1 - correct[subset]) + difference[subset]).sum(0)
        totals[:, :, 13] = options[subset].sum(0)
        totals[:, :, 14] = wins[subset].sum(0)
        totals[:, :, 15] = gains.min(0) < -1
        totals[:, :, 16] = np.minimum(0, gains.min(0))
    ends = [*r["changes"], len(r["truth"])]
    for a, b in itertools.pairwise(ends):
        delay = [-1] * len(RULES)
        for pos, tag in enumerate(positions):
            if a <= tag + w < b:
                for index, v in enumerate(seen[pos, 0]):
                    if v and delay[index] < 0:
                        delay[index] = tag + w - a
        delays.append(delay)
    return totals, delays


def combine(rows):
    stats = np.stack(rows)
    values = stats.sum(0)
    values[:, :, -1] = stats[:, :, :, -1].min(0)
    return values


def summary(data, people):
    survey = {name: combine([data[f"{i}/survey/{name}"] for i in range(1, 6)]) for name in WORLDS}
    for scene, vals in HISTORY.items():
        demand(survey[scene][0, 1, 11:13].tolist() == vals, "earlier subset")
    total = combine([survey[w] for w in TARGETS])[1]
    checks = dict(
        historical=all(4 * survey[w][1, 3, 12] >= 3 * n for w, (n, _) in HISTORY.items()),
        groups=all(
            t[1, 3, 8] >= max(t[1, 0, 8], t[1, 3, 9])
            for k, t in data.items()
            if k.split("/")[1] == "survey" and k.split("/")[2] in TARGETS
        ),
        rivals=all(total[3, 8] > total[j, 8] for j in (1, 2, 4, 5, 6)),
        people=all(x[3] >= 0 for x in people.values()),
        safety=all(t[1, 3, 16] >= -1 for t in data.values()),
    )
    return {k: v.tolist() for k, v in survey.items()}, checks


def score(path):
    verify(path)
    stamp = hashlib.sha256()
    counts = Counter()
    paths = {}
    people = {}
    waiting = {}
    with path.open("rb") as f:
        for j, line in enumerate(f, 1):
            r = json.loads(line)
            group, arm, scene = r["data"], r["arm"], r["world"]
            key = f"{group}/{arm}/{scene}"
            counts[key] += 1
            scores, delays = evaluate(r, stamp)
            paths.setdefault(key, []).append(scores)
            if arm == "survey" and scene in TARGETS:
                people.setdefault(f"{group}/{r['person']}", np.zeros(len(RULES), int))[:] += (
                    scores[1, :, 8] - scores[1, 0, 8]
                )
            if arm == "survey":
                for k, col in enumerate(delays):
                    label = f"{scene}/{CELLS[k]}"
                    bins = waiting.setdefault(label, np.zeros((len(RULES), 145), int))
                    for i, value in enumerate(col):
                        bins[i, value + 1] += 1
            if j % 4096 == 0:
                print(j, flush=True)
    demand(sum(counts.values()) == 17664 and len(people) == 75 and len(paths) == 64, "coverage")
    data = {k: combine(v) for k, v in paths.items()}
    survey, checks = summary(data, people)
    control = null()
    print(checks, control["both"])
    return dict(
        schema="tfcd.paired-shift.v1",
        protocol=PLAN,
        source=INPUT,
        fields=FIELDS,
        rules=RULES,
        modes=["raw", "limited"],
        trace=stamp.hexdigest(),
        counts=dict(counts),
        survey=survey,
        groups={k: v.tolist() for k, v in data.items()},
        people={k: v.tolist() for k, v in people.items()},
        delays={k: v.tolist() for k, v in waiting.items()},
        neutral=control,
        checks=checks,
        advance=all(checks.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, score(args.path))
