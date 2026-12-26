"""Measure a single personal loss allowance without asking for any answer before acting."""

import argparse
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, matrices, orders, source
from frozen_forecasts import FAMILIES, FIRST, ROOT, faults, inputs, propose
from seed_receipt_scores import build

from tfcd.artifacts import digest

PLAN = "79fbf6623d6f0ffa4bdfd869a23397c62145f937137fe9e9a9f6d7e5ffe3d96e"
PARENT = "4b10361cc0f98d3c8a7cafc4e5fc6d185d175030a5de18cfee5c28c838e088d3"
ORDER = "a92ad19cce66269f2b6956c57294f8df034a93b0eb14b3eeabd713e8cdb697b7"
TAGS = (
    "full/draw",
    "full/file",
    "same/draw",
    "same/file",
    "same/back",
    "early/draw",
    "early/file",
    "unique/draw",
    "unique/file",
)
OFFERS = ("rolling", "default", "knn48")
RULES = ("first", "line", "once")
COLUMNS = [
    "score",
    "tried",
    "first_win",
    "later_win",
    "later_loss",
    "prefix",
    "behind",
    "worst",
    "ahead",
    "equal",
]
BASE = [
    "size",
    "local",
    "default",
    "knn48",
    "rolling",
    "asked",
    "direct",
    "paid",
    "late",
    "all_ceiling",
    "active_ceiling",
]


def sequences(data, rows, label):
    """Restore the older seven order controls and the two full-length readings."""
    ids, y, parts = data
    seed = DRAWS_ALL[label.split("/")[0]]
    for i, row in enumerate(rows):
        rng = np.random.default_rng([i + 200 + seed, hard.SEEDS["real_te"]])
        picked = hard.draw_balanced(parts, y, rng)[2]
        persons = ids[picked]
        truth = y[picked]
        demand(
            persons.tolist() == row["person"] and truth.tolist() == list(map(int, row["truth"])),
            "HAR identity",
        )
        both = {model: matrices(row, model) for model in FAMILIES}
        for who in np.unique(persons):
            ix = np.flatnonzero(persons == who)
            available = {
                "full/draw": ix,
                "full/file": ix[picked[ix].argsort()],
                **dict(orders(ix, picked, parts[picked])),
            }
            for tag, take in available.items():
                target = truth[take].tolist()
                for model in FAMILIES:
                    options = both[model][:, take].tolist()
                    yield tag, model, i, int(who), target, options[:-2], options[-2]


def act(home, offer, feedback, rule):
    """The callback is given only the index of the mature, actually played action."""
    chosen = []
    credit = int(rule == "line")
    first = None
    for t, h in enumerate(home):
        j = t - 5
        if j >= 0 and chosen[j] != home[j] and rule != "once" and feedback(j) == chosen[j]:
            credit += 1 if j == first and rule == "first" else 2
        a = h
        if offer[t] != h:
            if first is None:
                first = t
                a = offer[t]
                credit -= int(rule == "line")
            elif credit > 0:
                a = offer[t]
                credit -= 1
        chosen.append(a)
    return chosen


def stats(y, h, chosen):
    net = low = attempts = won = good = bad = 0
    for actual, base, current in zip(y, h, chosen, strict=True):
        if current != base:
            right = current == actual
            if attempts == 0:
                won = int(right)
            else:
                good += right
                bad += not right
            attempts += 1
            net += 1 if right else -1
            low = min(net, low)
    home = sum(x == z for x, z in zip(y, h, strict=True))
    demand(low >= -1 and net == 2 * won - int(attempts > 0) + good - bad, "one loss")
    return [
        home + net,
        int(attempts > 0),
        won,
        good,
        bad,
        int(low < 0),
        int(net < 0),
        low,
        int(net > 0),
        int(net == 0),
    ]


def run(y, opts, knn):
    counts = faults(y, opts)
    c = [opts[propose(counts[i - 4])][i] for i in range(FIRST, len(y))]
    y, h, d, k = [s[FIRST:] for s in (y, opts[1], opts[0], knn)]

    def points(actions):
        return sum(x == z for x, z in zip(y, actions, strict=True))

    paid, which, _ = build(y, h, c, "rolling", 1)
    late, waiting, _ = build(y, h, c, "late", 1)
    first = next((j for j, v in enumerate(h) if v != c[j]), None)
    used = int(first is not None)
    win = int(first is not None and y[first] == c[first])
    limit = min(2, len(y) - points(h))
    base = [
        len(y),
        points(h),
        points(d),
        points(k),
        points(c),
        used,
        win,
        points(paid),
        points(late),
        limit,
        limit * used,
    ]
    log = bytes([*c, *paid, *which, *late, *waiting])
    table = {}
    for name, offer in zip(OFFERS, (c, d, k), strict=True):
        for rule in RULES:
            actions = act(h, offer, y.__getitem__, rule)
            log += bytes(actions)
            table[name + "-" + rule] = stats(y, h, actions)
            if name == "rolling" and rule == "first":
                expected = late.copy()
                if first is not None:
                    expected[first] = c[first]
                demand(
                    actions == expected and points(actions) == points(late) - used + win,
                    "late comparison",
                )
    return base, table, log, bytes([*paid, *which]), bytes([*late, *waiting])


def panel(data, rows, label, parent, prior):
    values = {}
    mark = {}
    check = {}
    for tag, model, i, who, y, opts, knn in sequences(data, rows, label):
        pack = values.setdefault(model, {})
        key = model, tag
        if tag not in pack:
            pack[tag] = dict(
                ref=[0] * len(BASE),
                policies={s + "-" + rule: [0] * len(COLUMNS) for s in OFFERS for rule in RULES},
            )
            mark[key] = hashlib.sha256()
        item = pack[tag]
        base, table, log, paid, late = run(y, opts, knn)
        header = bytes([i, who, base[0]])
        mark[key].update(header + log)
        if tag == "full/draw":
            for name, tape in (("rolling-1", paid), ("late-1", late)):
                check.setdefault((model, name), hashlib.sha256()).update(header + tape)
        item["ref"] = [a + b for a, b in zip(item["ref"], base, strict=True)]
        for name, row in table.items():
            acc = item["policies"][name]
            for j, x in enumerate(row):
                acc[j] = min(acc[j], x) if j == 7 else acc[j] + x
    for model in FAMILIES:
        old = parent["cells"][model][label]
        for tag in TAGS:
            item = values[model][tag]
            item["trace"] = mark[model, tag].hexdigest()
            v = item["ref"]
            if tag == "full/draw":
                demand(
                    v[1:5] == [old["scores"][key] for key in ("local", "default", "knn48", "rolling")],
                    "baselines",
                )
                for j, name in enumerate(("rolling-1", "late-1")):
                    row = old["policies"][name]
                    demand(
                        v[7 + j] == row["score"] and check[model, name].hexdigest() == row["trace"],
                        "matched policy",
                    )
            elif tag != "full/file":
                demand(
                    [v[2], v[1], v[3]] == prior["cells"][label]["cells"][model][tag]["references"][:3],
                    "file votes",
                )
    return values


def score(har, folder):
    study = ROOT / "research"
    old = study / "evidence/seed-receipt.json"
    ordered = study / "evidence/file-order.json"
    demand(
        digest(study / "FIRST_RISK_PROTOCOL.md") == PLAN
        and digest(old) == PARENT
        and digest(ordered) == ORDER,
        "protocol",
    )
    parent = json.loads(old.read_bytes())
    prior = json.loads(ordered.read_bytes())
    _, groups = inputs(folder)
    data = source(har)
    cells = {}
    for label, rows in groups.items():
        cells[label] = panel(data, rows, label, parent, prior)
        print(label, cells[label]["native"]["full/draw"]["policies"]["rolling-first"], flush=True)
    return dict(
        schema="tfcd.first-risk.v1",
        protocol=PLAN,
        parent=PARENT,
        order=ORDER,
        har=digest(har),
        ledger=parent["ledger"],
        primary="rolling-first",
        fields=COLUMNS,
        refs=BASE,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.output, score(args.har, args.folder))
