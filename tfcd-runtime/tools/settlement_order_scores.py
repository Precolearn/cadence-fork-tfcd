"""Keep proposals fixed while crossing the first-loss and settlement clocks."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, matrices, source
from frozen_forecasts import FAMILIES, ROOT, inputs, propose
from matched_order_scores import orderings, separate

from tfcd.artifacts import digest

PLAN = "5dc95eef86c1a9ee2eb691265d82012744808045687ad7defa3092051030f0ab"
PARENT = "095e5e4b4cf721f280cd4644a6ab818428dcfd69ebc8d316b7d9023c2ffcf738"
METHODS = ["locked", "history", "recent", "covered", "balanced", "knn"]
PANELS = ["draw", "file", "dd", "df", "fd", "ff"]
FACTORS = ["normal", "retry", "fast", "both"]
COLUMNS = [
    "raw",
    *FACTORS,
    "first_loss",
    "attempted",
    "behind",
    "retry_behind",
    "fast_behind",
    "both_behind",
    "retry_minus_two",
    "both_minus_two",
    "interaction_up",
    "interaction_down",
    "only_joint",
    "actions",
]
BASE = ["people", "size", "home", "knn", "single16", "single20", "waiting"]
PAIR = [0, 3, 12, 15]


def predictions(y, options, reference):
    # Personal clock t sees replies through j=t-5 inclusive.
    m = len(options)
    misses = [[0] * m, [0] * m]
    totals = [0, 0]
    prefix = [[0] * m]
    views = [[] for _ in METHODS]
    wait = 0
    fixed = None
    for j, truth in enumerate(y[:-5]):
        totals[truth] += 1
        current = prefix[-1].copy()
        for k, row in enumerate(options):
            if row[j] != truth:
                current[k] += 1
                misses[truth][k] += 1
        prefix.append(current)
        t = j + 5
        if t < 20:
            continue
        cumulative = propose(current)
        if fixed is None:
            fixed = cumulative
        recent = propose([v - w for v, w in zip(current, prefix[-17], strict=True)])
        a, b = totals
        if a and b:
            covered = cumulative
            scaled = [p * b + q * a for p, q in zip(*misses, strict=True)]
            leader = min(range(m), key=scaled.__getitem__)
            equal = leader if (scaled[0] - scaled[leader]) * (a + b) >= 6 * a * b else 0
        else:
            wait += 1
            covered = equal = 1
        for k, pick in enumerate((fixed, cumulative, recent, covered, equal)):
            views[k].append(options[pick][t])
        views[5].append(reference[t])
    if len(set(y[:16])) == 2:
        demand(views[1] == views[3], "covered")
    return views, wait


def settle(gains, delay, retry):
    credit = 1
    payments = [0] * (len(gains) + delay)
    acted = []
    first = True
    net = minimum = 0
    for t, point in enumerate(gains):
        credit += payments[t]
        use = point if credit and point else 0
        if use:
            credit -= 1
            if first:
                payments[t + delay] = int(use > 0 or retry)
                first = False
            elif use > 0:
                payments[t + delay] = 2
        net += use
        minimum = min(minimum, net)
        acted.append(use)
    demand(minimum >= -1 - int(retry), "floor")
    return net, minimum, acted


def grade(gains, sign):
    def stamp(values):
        sign.update(bytes(v + 1 for v in values))

    stamp(gains)
    first = next((v for v in gains if v), 0)
    nets = []
    lows = []
    for lag, retry in ((5, False), (5, True), (1, False), (1, True)):
        total, low, acted = settle(gains, lag, retry)
        nets.append(total)
        lows.append(low)
        stamp(acted)
        if lag == 5 and not retry:
            actual = sum(v != 0 for v in acted)
    a, b, c, d = nets
    if first >= 0:
        demand(a == b and c == d, "refund without loss")
    else:
        demand(a == c == -1, "lock")
    ix = d - b - c + a
    return [
        sum(gains),
        *nets,
        int(first < 0),
        int(first != 0),
        *[int(v < 0) for v in nets],
        int(lows[1] == -2),
        int(lows[3] == -2),
        int(ix > 0),
        int(ix < 0),
        int(a == b == c and a != d),
        actual,
    ]


def person(seq, truth, columns, sign):
    def pick(v):
        return [v[k] for k in seq]

    y = pick(truth)
    options = [pick(a) for a in columns[:-2]]
    reference = pick(columns[-2])
    schemes, missing = predictions(y, options, reference)
    home = options[1][20:]
    hold = [1 if z != h else -1 for z, h in zip(y[20:], home, strict=True)]
    single = int(len(set(y[:16])) == 1)
    meta = [
        1,
        len(hold),
        hold.count(-1),
        sum(p == q for p, q in zip(reference[20:], y[20:], strict=True)),
        single,
        int(len(set(y[:20])) == 1),
        missing,
    ]
    sign.update(len(seq).to_bytes(2, "little"))
    sign.update(np.asarray(seq, dtype="<u2").tobytes())
    sign.update(bytes(y))
    scores = []
    for col in schemes:
        gains = [gain if p != h else 0 for gain, p, h in zip(hold, col, home, strict=True)]
        scores.append(grade(gains, sign))
    demand(scores[5][0] == meta[3] - meta[2], "knn")
    return np.asarray(meta + [v for s in scores for v in s], dtype=int)


def new():
    return np.zeros((6, len(BASE) + len(METHODS) * len(COLUMNS)), dtype=int)


def pack(table):
    return [
        dict(base=v[: len(BASE)].tolist(), scores=v[len(BASE) :].reshape(len(METHODS), -1).tolist())
        for v in table
    ]


def compare(tab, old):
    for dst, row in enumerate(tab):
        h = row["base"]
        fixed, rolling = row["scores"][:2]
        if dst < 2:
            prev = old["before"][dst]
            demand(h[1:4] == prev[:3] and rolling[:2] == prev[3:5] and rolling[5] == prev[8], "full")
        else:
            prev = old["paired"][PAIR[dst - 2]]
            demand(
                h[1:4] == [prev[j] for j in (0, 1, 3)]
                and rolling[:2] == prev[4:6]
                and rolling[5] == prev[9]
                and fixed[:2] == prev[14:16]
                and fixed[5] == prev[19],
                "common",
            )


def score(har, folder):
    prior = ROOT / "research/evidence/matched-order.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/SETTLEMENT_ORDER_PROTOCOL.md") == PLAN,
        "protocol",
    )
    last = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    ids, y, parts = source(har)
    cases = {}
    total = defaultdict(new)
    people = defaultdict(new)
    census = defaultdict(new)
    for label, rows in groups.items():
        first = DRAWS_ALL[label.split("/")[0]]
        partial = defaultdict(new)
        mark = hashlib.sha256()
        for i, row in enumerate(rows):
            rng = np.random.default_rng([i + 200 + first, hard.SEEDS["real_te"]])
            sample = hard.draw_balanced(parts, y, rng)[2]
            owners = ids[sample]
            truth = y[sample].tolist()
            demand(owners.tolist() == row["person"] and truth == list(map(int, row["truth"])), "identity")
            answers = {model: matrices(row, model).tolist() for model in FAMILIES}
            for who in sorted(set(row["person"])):
                draw = np.flatnonzero(owners == who).tolist()
                file = sorted(draw, key=sample.__getitem__)
                for name, raw in (("all", file), ("unique", separate(file, parts[sample]))):
                    mixed = list(orderings(sorted(raw), raw, truth))
                    seqs = [sorted(raw), raw, *[mixed[j] for j in PAIR]]
                    for model, cols in answers.items():
                        key = model + "/" + name
                        mark.update(bytes((i, who)))
                        results = np.asarray([person(seq, truth, cols, mark) for seq in seqs])
                        demand(
                            all(results[j, len(BASE)] == results[j + 1, len(BASE)] for j in (2, 4)),
                            "frozen",
                        )
                        partial[key] += results
                        total[key] += results
                        people[key + "/" + str(who)] += results
                        for j, row_score in enumerate(results):
                            suffix = "/single" if row_score[4] else "/both"
                            census[key + suffix][j] += row_score
        view = {key: pack(tab) for key, tab in partial.items()}
        for key, tab in view.items():
            compare(tab, last["cells"][label]["groups"][key])
        cases[label] = dict(groups=view, trace=mark.hexdigest())
        print(label, view["native/all"][1]["scores"][1][:5], flush=True)
    return dict(
        schema="tfcd.settlement-order.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        ledger=last["ledger"],
        methods=METHODS,
        panels=PANELS,
        fields=COLUMNS,
        base=BASE,
        cells=cases,
        people={k: pack(v) for k, v in people.items()},
        coverage={k: pack(v) for k, v in census.items()},
        totals={k: pack(v) for k, v in total.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    save(args.output, score(args.har, args.folder))
