"""Bound menu quality and price causal choices on a fixed learning trajectory."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict, deque
from itertools import pairwise
from pathlib import Path

from fault_eval import demand, save
from frozen_forecasts import propose
from learning_eval import SWITCHES
from live_context_eval import DRAWS_ALL, LIMITS, PARENT, PLAN, ROOT

from tfcd.artifacts import digest

WARM = 60
BUDGETS = (0, 1, 2, 4, 8)
FIELDS = (
    "right",
    "tried",
    "wins",
    "lost",
    "first",
    "first_loss",
    "ever_down",
    "end_down",
    "deepest",
    "early",
    "slots",
)
SAFETY = ("open", "one", "first")
VIEWS = [
    (name, owner, lag, window)
    for name in ("all", "pair")
    for owner in ("individual", "shared")
    for lag in (1, 5)
    for window in (0, 16)
]


def best_path(gains, guard):
    """An offline upper bound. A larger net dominates at the same slot and switch allowance."""
    size = len(gains[0])
    high = max(BUDGETS)
    values = [[0] * size for _ in range(high + 1)]
    for row in gains:
        lower = -1 if guard else -len(gains) - 1
        best = [max(v) for v in values]
        for k, old in enumerate(values):
            move = best[k - 1] if k else -(10**6)
            for j, delta in enumerate(row):
                result = max(move, old[j]) + delta
                old[j] = result if result >= lower else -(10**6)
    return [max(values[k]) for k in BUDGETS]


def ceilings(gains, owners, reverse):
    people = defaultdict(list)
    for row, who in zip(gains, owners, strict=True):
        people[who].append(row)
    cuts = [0, *([s - WARM for s in SWITCHES] if reverse else []), len(gains)]
    segments = sum(max(map(sum, zip(*gains[a:b], strict=True))) for a, b in pairwise(cuts))
    shared = best_path(gains, False)

    def personal(guard):
        return list(map(sum, zip(*(best_path(p, guard) for p in people.values()), strict=True)))

    everyone = personal(False)
    budget = personal(True)
    demand(
        all(p >= s and p >= q for p, s, q in zip(everyone, shared, budget, strict=True)), "nested oracles"
    )
    return [segments, sum(max(row) for row in gains), *shared, *everyone, *budget]


def leaders(errors, owners, lag, personal, window):
    """Feed only errors of rows that arrived. Allocation is separate from accounting."""
    scores = defaultdict(lambda: [0] * len(errors[0]))
    history = defaultdict(deque)
    for t, who in enumerate(owners):
        j = t - lag
        if j >= 0:
            key = owners[j] if personal else None
            current = scores[key]
            for k, v in enumerate(errors[j]):
                current[k] += v
            if window:
                past = history[key]
                past.append(j)
                if len(past) > window:
                    expired = past.popleft()
                    for k, v in enumerate(errors[expired]):
                        current[k] -= v
        if t >= WARM:
            yield propose(scores[who if personal else None])


def account(offers, owners, lag, rule):
    """A first win earns two units under 'one' and one under 'first'."""
    funds = defaultdict(lambda: 1)
    refunds = [0] * len(owners)
    seen = set()
    result = []
    for t, who in enumerate(owners):
        if t >= lag:
            funds[owners[t - lag]] += refunds[t - lag]
        x = offers[t]
        allowed = x and (rule == "open" or funds[who] > 0)
        if allowed:
            funds[who] -= 1
            if x > 0:
                refunds[t] = 1 if rule == "first" and who not in seen else 2
            seen.add(who)
        result.append(x if allowed else 0)
    return result


def measure(used, owners, home, early, demand_floor, slots):
    gain = Counter()
    worst = Counter()
    visited = set()
    first_loss = 0
    for who, x in zip(owners, used, strict=True):
        if not x:
            continue
        if who not in visited:
            first_loss += int(x < 0)
            visited.add(who)
        gain[who] += x
        worst[who] = min(worst[who], gain[who])
    deepest = -min(worst.values(), default=0)
    demand(not demand_floor or deepest <= 1, "individual loss")
    return [
        home + sum(used),
        used.count(1) + used.count(-1),
        used.count(1),
        used.count(-1),
        len(visited),
        first_loss,
        sum(v < 0 for v in worst.values()),
        sum(v < 0 for v in gain.values()),
        deepest,
        sum(used[j] for j in early),
        slots,
    ]


def analyze(row, model, mark):
    path = row["paths"][model]
    truth = row["truth"]
    who = row["owners"]
    cols = [path["default"], path["home"], *path["banks"]]
    errors = [[int(bits[t] != y) for bits in cols] for t, y in enumerate(truth)]
    gains = [[r[1] - v for v in r] for r in errors[WARM:]]
    owners = who[WARM:]
    home = len(gains) - sum(r[1] for r in errors[WARM:])
    knn = sum(x == y for x, y in zip(row["knn"][WARM:], truth[WARM:], strict=True))
    flip = row["world"] == "reversing"
    early = [j - WARM for c in SWITCHES for j in range(c, c + 20)] if flip else []
    upper = ceilings(gains, owners, flip)
    unavoidable = len(gains) - home - upper[1]
    choices = {}

    def apply(name, slots, lag):
        mark.update(bytes(slots))
        offered = [v[k] for v, k in zip(gains, slots, strict=True)]
        for method in SAFETY:
            used = account(offered, owners, lag, method)
            mark.update(bytes(v + 1 for v in used))
            choices[name + "/" + method] = measure(
                used, owners, home, early, method != "open", sum(k >= 2 for k in slots)
            )

    apply("default", [0] * len(gains), 1)
    for menu, group, lag, window in VIEWS:
        masks = errors if menu == "all" else [v[:2] for v in errors]
        slots = list(leaders(masks, who, lag, group == "individual", window))
        apply(f"{menu}/{group}/{lag}/{window}", slots, lag)
    demand(choices["default/open"][0] <= home + upper[2] and unavoidable >= 0, "upper bound")
    return dict(
        home=home,
        knn=knn,
        people=len(set(owners)),
        all_wrong=unavoidable,
        ceilings=[v + home for v in upper],
        choices=choices,
    )


def score(folder):
    raw = folder / "live.gz"
    source = json.loads((folder / "live.json").read_bytes())
    demand(
        source["protocol"] == PLAN == digest(ROOT / "research/LIVE_CONTEXT_PROTOCOL.md")
        and source["parent"] == PARENT == digest(ROOT / "research/evidence/vote-offset.json")
        and source["ledger"] == digest(raw),
        "origin",
    )
    data = {}
    with gzip.open(raw, "rt") as stream:
        for track in DRAWS_ALL:
            for world in ("reversing", "fixed"):
                mark = hashlib.sha256()
                record = {arm: [] for arm in LIMITS}
                for i in range(20):
                    row = json.loads(next(stream))
                    demand((row["index"], row["track"], row["world"]) == (i, track, world), "key")
                    for arm in LIMITS:
                        record[arm].append(analyze(row, arm, mark))
                data[track + "/" + world] = dict(
                    arms={k: reduce_rows(rows) for k, rows in record.items()}, trace=mark.hexdigest()
                )
                print(track, world, flush=True)
        demand(not stream.read(), "unexpected extra row")
    return dict(
        schema="tfcd.live-context.v1",
        trace=source,
        protocol=PLAN,
        cells=data,
        fields=list(FIELDS),
        budgets=list(BUDGETS),
    )


def reduce_rows(rows):
    choices = {}
    for key in rows[0]["choices"]:
        entries = [v["choices"][key] for v in rows]
        choices[key] = [(max if i == 8 else sum)(col) for i, col in enumerate(zip(*entries, strict=True))]
    return dict(
        **{k: sum(q[k] for q in rows) for k in ("home", "knn", "people", "all_wrong")},
        ceilings=list(map(sum, zip(*(q["ceilings"] for q in rows), strict=True))),
        pairs=[
            [
                q["home"],
                q["knn"],
                q["choices"]["default/open"][0],
                q["choices"]["all/individual/1/0/one"][0],
            ]
            for q in rows
        ],
        choices=choices,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, score(args.folder))
