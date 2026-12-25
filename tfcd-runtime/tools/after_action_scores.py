"""Quantify which gains require a response before the disputed action is issued."""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from fault_eval import demand
from qualified_check_scores import (
    ARMS,
    ROOT,
    decide,
    evaluate,
    partition,
    read_part,
    routes,
    trace_payoff,
)

from tfcd.artifacts import digest, write

PLAN = "597e596b2447579bcd60a08cdd938ba048bac4d08e9f9d3ebd17411fcc057513"
PARENT = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
METHODS = ("before", "shadow", "always", "zero", "safe1", "safe2", "naive1", "naive2")


def decisions(sequence, rule, error=0):
    demand(rule in METHODS and error >= 0, "rule")
    if rule in ("before", "shadow"):
        # In the shadow run, the verified answer can still schedule later checks.
        # The paid action is always local and cannot be undone.
        n, records = decide(sequence, "started", error)
        if rule == "shadow":
            records = [(0 if cost else a, cost) for a, cost in records]
        return n, records
    if rule == "always":
        demand(error == 0, "no votes")
        return 0, [(1, 0)] * len(sequence)
    credit = 0 if rule == "zero" else int(rule[-1])
    cautious = rule.startswith("safe")
    settled = False
    used = 0
    records = []
    for _, won in sequence:
        if credit == 0:
            records.append((0, 0))
            continue
        # Already committed to C. The vote can only influence later choices.
        used += 1
        yes = bool(won) ^ (used == error)
        if cautious and yes and not settled and credit <= 2:
            used += 1
            confirm = bool(won) ^ (used == error)
            credit += 1 if confirm else -1
            settled = not confirm
            records.append((1, 2))
        else:
            credit += 1 if yes else -1
            if cautious and yes and not settled:
                credit -= 2
                settled = True
            records.append((1, 1))
        demand(credit >= 0, "account")
    demand(used >= error, "fault not reached")
    return used, records


def upper(paths):
    """Optimize only across observed return cases with free perfect feedback after each action."""
    labels = Counter()
    mass = Counter()
    children = defaultdict(set)
    depth = 0
    for path in paths:
        history = ()
        depth = max(depth, len(path))
        for key, d in path:
            demand(d in (-1, 1), "payoff")
            node = (*history, key)
            children[history].add(node)
            labels[key] += d
            mass[node] += d
            history = (*node, d)

    @cache
    def value(prev, money):
        total = 0
        for node in children.get(prev, ()):
            home = sum(value((*node, d), money) for d in (-1, 1))
            if money:
                take = mass[node] + sum(value((*node, d), money + d) for d in (-1, 1))
                home = max(home, take)
            total += home
        return total

    opt = [value((), b) for b in (0, 1, 2, depth)]
    free = sum(max(v, 0) for v in mass.values())
    simple = sum(max(v, 0) for v in labels.values())
    demand(opt[-1] == free and opt == sorted(opt) and opt[0] == 0 and simple <= free, "oracle")
    return dict(keys=simple, history=opt, nodes=len(mass), depth=depth)


def personal(cases, rule, size):
    people = [0] * size
    loss = [0] * size
    each = [0] * size
    for changes, back, keys in cases:
        if not back:
            continue
        pairs = tuple(zip(keys, (q[0] for q in changes), strict=True))
        count, clean = decisions(pairs, rule)
        _, v = trace_payoff(changes, clean)
        floor = v.copy()
        for j in range(1, count + 1):
            _, rows = decisions(pairs, rule, j)
            _, other = trace_payoff(changes, rows)
            for k in v.keys() | other.keys():
                if 160 <= k < 160 + size:
                    floor[k] = min(floor[k], other[k])
        for col in floor:
            if 160 <= col < 160 + size:
                i = col - 160
                people[i] += v[col]
                loss[i] = max(loss[i], v[col] - floor[col])
                each[i] += floor[col]
    return dict(clean=people, single=[a - b for a, b in zip(people, loss, strict=True)], stream=each)


def panel(raw, old):
    size = old["size"]
    _, _, target, part = partition(raw)
    cases, _ = routes(raw, part, "started", size)
    spec = dict(events=len(raw), target=list(map(int, target)), unit=part["unit"], cases=cases)
    demand(spec["target"][190] == old["required"], "target")
    limits = upper(
        [
            [(key, 2 * int(won) - 1) for key, (won, _) in zip(keys, changes, strict=True)]
            for changes, back, keys in cases
            if back
        ]
    )
    methods = {}
    for rule in METHODS:
        result = evaluate(spec, rule, simulate=decisions)
        people = personal(cases, rule, size)
        for label, values in people.items():
            risk = result["risk"][label]
            demand(risk["protected"] == sum(q >= 0 for q in values) + 30 - size, "subject padding")
            risk.update(protected=sum(q >= 0 for q in values), minimum=min(values))
        methods[rule] = dict(**result, individual=people)
    before = methods["before"]
    demand(before == {k: v for k, v in old["methods"]["started"].items() if k != "coverage"}, "before")
    shadow = methods["shadow"]
    for level in ("clean", "single", "stream"):
        demand(before["risk"][level]["votes"] == shadow["risk"][level]["votes"], "vote timing")
    demand(
        shadow["risk"]["clean"]["gain"] == before["return_direct"][0] - before["return_direct"][1],
        "paid actions",
    )
    demand(methods["zero"]["risk"]["clean"]["gain"] == 0, "zero allowance")
    for b in (1, 2):
        row = methods[f"safe{b}"]["risk"]
        demand(row["stream"]["prefix"] >= -b and row["clean"]["gain"] <= limits["history"][b], "ceiling")
    return dict(events=len(raw), required=old["required"], size=size, upper=limits, methods=methods)


def score(folder):
    root = ROOT / "research"
    prior = root / "evidence/qualified-check.json"
    demand(digest(root / "AFTER_ACTION_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "inputs")
    old = json.loads(prior.read_bytes())
    panels = {}
    for tag, ref in old["trace"]["trials"].items():
        data = read_part(folder / (tag + ".bin.gz"), ref)
        demand((data[:, 0] < 2).all(), "layout")
        panels[tag] = {}
        for j, name in enumerate(ARMS):
            out = panel(data[data[:, 0] == j], old["trials"][tag][name])
            panels[tag][name] = out
            print(tag, name, out["required"], out["upper"]["history"], flush=True)
    return dict(schema="tfcd.after-action.v1", protocol=PLAN, parent=PARENT, panels=panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "destination")
    write(args.output, score(args.folder))
