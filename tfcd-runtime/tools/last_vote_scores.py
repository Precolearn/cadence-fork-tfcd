"""A sharp last-vote cost for one path and an optimistic allocation across paired paths."""

import argparse
import itertools
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from fault_eval import demand
from identity_cost_scores import cut
from owner_balance_scores import fee
from qualified_check_scores import ARMS, ROOT, members, partition, read_part

from tfcd.artifacts import digest, write

PLAN = "240bea04425e17fbcaaf6458748cf7ef3601745d7924c580c37becfc0fdb8e3f"
PARENT = "2f8b65ac4d70e24fc64a5a7f7125e559824ca4813d14b314f0d0838567bc4af7"
EARLIER = "b9f347c18e6a7635a307486df885d53fc6657b967ee2e1ba3b737c742dea0738"
TRACES = {
    "qualified-check": "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118",
    "paired-replay": "c5423f4907b0f888b51fc80ad2fe44e2cb401f1b84679a67ed62f73b66b79940",
    "personal-limit": "4007d50dfd695ffb4d3b7822346284a04857f83139515e12a5eb5e95af0fb877",
    "veto-memory": PARENT,
}


def price(g):
    return fee(g) + int(g > 0)


def witness(answers, fault=0):
    """Target len(answers) on the all-positive word only. Stay safe on every word."""
    size = len(answers)
    votes = 0
    decisions = []
    stop = exposed = False

    def ask(i):
        nonlocal votes
        votes += 1
        return bool(answers[i]) ^ (votes == fault)

    for i in range(size):
        if not stop:
            if i == 0:
                a, b = ask(i), ask(i)
                exposed = a != b
                stop = not (ask(i) if exposed else a)
            elif size > 2 and i <= (size + 1) // 2 and not ask(i):
                # One negative among subsequent singletons may be a false negative.
                # A tie consumes the fault; risking this item is now covered by item one.
                if exposed or not ask(i):
                    stop = True
                else:
                    exposed = True
        decisions.append(not stop)
    return votes, decisions


def finite(maximum):
    rows = []
    for g in range(maximum + 1):
        trials = safe = highest = best = 0
        all_min = g
        for answers in itertools.product((0, 1), repeat=g):
            count, _ = witness(answers)
            for f in range(count + 1):
                votes, acts = witness(answers, f)
                points = 0
                for y, c in zip(answers, acts, strict=True):
                    points += c * (2 * y - 1)
                    demand(points >= 0, "negative prefix")
                safe += 1
                trials += votes
                highest = max(highest, votes)
                if all(answers):
                    best = max(best, votes)
                    all_min = min(all_min, points)
        demand(all_min == g and best == highest == price(g), "sharp price")
        rows.append([g, fee(g), highest, all_min, safe, trials])
    return rows


def split(raw, part, origin):
    pair = [[], []]
    pots = {"started": Counter(), "all": Counter()}
    for key, it in groupby(range(len(raw)), key=lambda t: bytes(raw[t, 1:6])):
        side, rep, model, _, world = key
        if world < 2:
            continue
        threshold = cut(side, rep + origin, model)
        group = list(it)
        eligible = members([int(part["key"][i]) for i in group], "started")
        values = {"started": [0, 0], "all": [0, 0]}
        for i, keep in zip(group, eligible, strict=True):
            late = int(256 * int(raw[i, 7]) + int(raw[i, 8]) >= threshold)
            if not late:
                pair[world - 2].append((key[:-1], bytes(raw[i, 6:]), keep))
            if world == 3 and part["delta"][i] > 0:
                values["all"][late] += 1
                if keep:
                    values["started"][late] += 1
        for method, (a, b) in values.items():
            if a + b:
                pots[method][a, b] += 1
    demand(pair[0] == pair[1], "change and return prefix")
    return pots, len(pair[0])


def minimum(caps, goal, limit, kind):
    """Minimize worst-case tickets at each total gain, independently in each row."""
    demand(kind in ("clean", "one", "alone"), "cost rule")
    tariff = fee if kind == "clean" else price
    dp = np.zeros(1, np.int32)
    for (early, late), count in sorted(caps.items()):
        cost = [
            tariff(g) + (tariff(max(0, g - late)) if kind != "alone" else 0)
            for g in range(early + late + 1)
        ]
        for _ in range(count):
            nxt = np.full(len(dp) + early + late, 10**8, np.int32)
            for g, f in enumerate(cost):
                col = nxt[g : g + len(dp)]
                np.minimum(col, dp + f, out=col)
            dp = nxt
    demand(np.all(dp[1:] >= dp[:-1]), "nonmonotone bound")
    return dict(
        limit=len(dp) - 1,
        needed=int(dp[goal]) if goal < len(dp) else None,
        possible=int(np.searchsorted(dp, limit, side="right") - 1),
    )


def entry(raw, meta, old, original=None):
    _, _, t, part = partition(raw)
    target = int(t[190])
    demand(target == old["required"] and len(raw) == old["events"], "reference")
    caps, prefix = split(raw, part, meta["origin"])
    limit = min(len(raw), old["first"] * 9 // 10)
    cells = {}
    for key, slots in caps.items():
        floors = {tr: minimum(slots, target, limit, tr) for tr in ("clean", "one", "alone")}
        if key == "started":
            if original is not None:
                demand(
                    floors["clean"] == original["floors"]["pool"]
                    and prefix == original["counts"]["mirrored"],
                    "prior bound",
                )
            actual = old["methods"]["veto"]["risk"]["stream"]
            need = minimum(slots, actual["gain"], limit, "one")["needed"]
            demand(need is not None and need <= actual["votes"], "cost above realized example")
        cells[key] = dict(hist=[[a, b, n] for (a, b), n in sorted(slots.items())], **floors)
    return dict(goal=target, cap=limit, mirrored=prefix, sets=cells)


def study(folders):
    ev = ROOT / "research/evidence"
    demand(
        digest(ev.parent / "LAST_VOTE_PROTOCOL.md") == PLAN
        and digest(ev / "owner-balance.json") == EARLIER,
        "inputs",
    )
    previous = json.loads((ev / "owner-balance.json").read_bytes())["panels"]
    parent = ev / "veto-memory.json"
    demand(digest(parent) == PARENT, "parent")
    old = json.loads(parent.read_bytes())["panels"]
    panels = {}
    for directory, (name, stamp) in zip(folders, TRACES.items(), strict=True):
        item = ev / (name + ".json")
        demand(digest(item) == stamp, "changed input")
        trace = json.loads(item.read_bytes())["trace"]
        demand(trace == json.loads((directory / "trace.json").read_bytes()), "raw source")
        for k, meta in trace["trials"].items():
            demand(k not in panels, "panel")
            rows = read_part(directory / (k + ".bin.gz"), meta)
            demand((rows[:, 0] < 2).all(), "unexpected controller")
            panels[k] = {
                arm: entry(rows[rows[:, 0] == j], meta, old[k][arm], previous.get(k, {}).get(arm))
                for j, arm in enumerate(ARMS)
            }
            print(k, flush=True)
    demand(set(old) == set(panels) and len(panels) == 31, "missing data")
    return dict(
        schema="tfcd.last-vote.v1",
        protocol=PLAN,
        parent=PARENT,
        earlier=EARLIER,
        paths=finite(12),
        panels=panels,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs=4, type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "existing result")
    write(args.output, study(args.folders))
