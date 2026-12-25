"""A first-observation lower bound for preserving the shared model's favorable outcomes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from fault_eval import demand
from identity_cost_scores import cut
from last_vote_scores import TRACES, price
from qualified_check_scores import ARMS, ROOT, members, partition, read_part

from tfcd.artifacts import digest, write

PLAN = "702d8a3eb65087789a68d440c3dd14f6b85beee2c31e998942f1f642158fdc0c"
PARENT = "d983ebd9a8c4d1940c347b4e1c424a46d3e314f937acf8695e069873ceae38a4"
VIEWS = {
    "blank": (),
    "signal": (0,),
    "answer": (0, 1),
    "support": (0, 1, 2, 3, 4),
    "clock": (0, 5),
    "both": tuple(range(6)),
}
EDGES = [
    ("blank", "signal"),
    ("signal", "answer"),
    ("answer", "support"),
    ("signal", "clock"),
    ("clock", "both"),
    ("support", "both"),
    ("both", "free"),
]


def decode(raw, meta, reference):
    _, _, value, part = partition(raw)
    demand(int(value[190]) == reference["goal"], "goal")
    paired = [[], []]
    events = []
    counts = Counter()
    seen = set()
    for code, iterator in groupby(range(len(raw)), key=lambda j: bytes(raw[j, 1:6])):
        demand(code not in seen, "split paths")
        seen.add(code)
        side, index, model, _, world = code
        rows = list(iterator)
        keep = members([int(part["key"][i]) for i in rows], "started")
        choices = [i for i, ok in zip(rows, keep, strict=True) if ok]
        if not choices:
            continue
        ticks = [int(raw[i, 7]) * 256 + int(raw[i, 8]) for i in choices]
        demand(ticks == sorted(set(ticks)), "order")
        idx = choices[0]
        threshold = cut(side, index + meta["origin"], model)
        pos = int(part["delta"][idx] > 0)
        cue = (int(part["key"][idx]), int(raw[idx, 13]), *map(int, raw[idx, 16:19]), ticks[0])
        demand(cue[0] in (3, 9, 11), "first admission")
        wins = [0, 0]
        for j, t in zip(choices, ticks, strict=True):
            if world >= 2 and t < threshold:
                paired[world - 2].append((code[:-1], bytes(raw[j, 6:])))
            if world == 3 and part["delta"][j] > 0:
                wins[int(t >= threshold)] += 1
        a, b = wins
        if a + b:
            counts[a, b] += 1
        events.append((cue, pos, world, a, b))
    demand(paired[0] == paired[1], "mirror")
    demand(
        [[a, b, n] for (a, b), n in sorted(counts.items())] == reference["sets"]["started"]["hist"],
        "capacities",
    )
    return events


def merge(x, y):
    """Add independent demands by minimizing spend at each total gain."""
    if len(x) < len(y):
        x, y = y, x
    if len(y) == 1:
        return x + y[0]
    best = np.full(len(x) + len(y) - 1, 10**8, np.int32)
    for i, z in enumerate(y):
        dest = best[i : i + len(x)]
        np.minimum(dest, x + z, out=dest)
    return best


def extra(g, y):
    # All worlds were already charged three for a compulsory first success.
    return max(0, price(g) + 2 * (1 - y) - 3)


@lru_cache(maxsize=1024)
def item(a, b, y, force):
    demand(0 <= y <= 1 and a + b >= y and min(a, b) >= 0, "path")
    results = []
    for g in range(a + b + 1 - (0 if force else y)):
        mirror = max(0, g - b)
        cost = extra(g, y) + extra(mirror, y) if force else price(g) + price(mirror)
        results.append(cost)
    return np.array(results, np.int32)


def pool(group):
    yes = np.array([3 * len(group)], np.int32)
    no = np.array([0], np.int32)
    initial = 0
    for y, world, a, b in group:
        if world == 3:
            initial += y
            if a + b:
                yes = merge(yes, item(a, b, y, True))
                no = merge(no, item(a, b, y, False))
    demand(len(yes) == len(no) + initial, "unprotected first opportunities")
    yes[: len(no)] = np.minimum(yes[: len(no)], no)
    return yes, initial


def table(events, features, goal, limit):
    groups = defaultdict(list)
    for cue, *path in events:
        groups[tuple(cue[i] for i in features)].append(path)
    slack = sum(a + b for _, _, _, a, b in events) - goal
    demand(slack >= 0, "unreachable")
    mandatory = cost = 0
    total = np.array([0], np.int32)
    for paths in groups.values():
        curve, count = pool(paths)
        if count > slack:
            mandatory += 1
            cost += 3 * len(paths)
        total = merge(total, curve)
    demand(
        len(total) == goal + slack + 1 and total[0] == 0 and (np.diff(total) >= 0).all(), "cost frontier"
    )
    need = int(total[goal])
    demand(need >= cost, "entry cost")
    return dict(
        groups=len(groups),
        forced=mandatory,
        base=cost,
        needed=need,
        possible=int(np.searchsorted(total, limit, side="right") - 1),
        curve=hashlib.sha256(total.astype("<u4").tobytes()).hexdigest(),
    )


def panel(raw, meta, reference):
    events = decode(raw, meta, reference)
    goal, limit = reference["goal"], reference["cap"]
    wins = reference["sets"]["started"]["one"]["limit"]
    views = {k: table(events, cols, goal, limit) for k, cols in VIEWS.items()}
    views["free"] = reference["sets"]["started"]["one"]
    for coarse, fine in EDGES:
        demand(
            views[coarse]["needed"] >= views[fine]["needed"]
            and views[coarse]["possible"] <= views[fine]["possible"],
            "information",
        )
    signals = []
    for key in (3, 9, 11):
        part = [v for v in events if v[0][0] == key]
        signals.append(
            [
                key,
                len(part),
                sum(t[1] for t in part),
                sum(t[2] == 3 for t in part),
                sum(t[1] for t in part if t[2] == 3),
            ]
        )
    return dict(
        goal=goal, cap=limit, slack=wins - goal, entries=len(events), signals=signals, views=views
    )


def study(folders):
    ev = ROOT / "research/evidence"
    ref = ev / "last-vote.json"
    demand(digest(ref) == PARENT and digest(ev.parent / "ENTRY_SIGNAL_PROTOCOL.md") == PLAN, "provenance")
    previous = json.loads(ref.read_bytes())["panels"]
    panels = {}
    for folder, (name, stamp) in zip(folders, TRACES.items(), strict=True):
        item = ev / (name + ".json")
        demand(digest(item) == stamp, "source")
        trace = json.loads(item.read_bytes())["trace"]
        demand(trace == json.loads((folder / "trace.json").read_bytes()), "trace")
        for key, meta in trace["trials"].items():
            data = read_part(folder / (key + ".bin.gz"), meta)
            demand((data[:, 0] < 2).all() and key not in panels, "arms")
            panels[key] = {
                arm: panel(data[data[:, 0] == index], meta, previous[key][arm])
                for index, arm in enumerate(ARMS)
            }
            print(key, flush=True)
    demand(set(previous) == set(panels) and len(panels) == 31, "missing panels")
    return dict(
        schema="tfcd.entry-signal.v1",
        protocol=PLAN,
        parent=PARENT,
        fields=["key", "paths", "wins", "returns", "return_wins"],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs=4, type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "existing result")
    write(args.output, study(args.folders))
