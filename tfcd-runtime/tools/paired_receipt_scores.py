"""Use two different disputed actions to support a cumulative rather than per-item decision."""

import argparse
import json
from collections import deque
from pathlib import Path

from deferred_check_scores import (
    ARMS,
    ROOT,
    panel,
    partition,
    read_part,
    routes,
    timelines,
)
from deferred_check_scores import play as original
from fault_eval import demand
from paired_replay_eval import PARENT, PLAN

from tfcd.artifacts import digest, write

RULES = ("original", *(f"{mode}-{lag}" for lag in (1, 4, 8, 32) for mode in ("replace", "skip", "early")))
PRIMARY = "replace-1"
LOCKED = ("original", PRIMARY, "skip-1")


def choose(times, style, vote):
    demand(style in RULES and style != "original", "strategy")
    mode, number = style.split("-")
    delay = int(number)
    balance = 0
    reserved = False
    pending = deque()
    actions = []
    for i, t in enumerate(times):
        demand(t >= 0 and (i == 0 or t > times[i - 1]), "clock")
        if balance:
            pending.append(i)
            balance -= 1
            actions.append((1, 0, 0))
            continue
        ready = not reserved and bool(pending) and t - times[pending[0]] >= delay
        old = 0
        if mode == "early" and ready:
            old = 1
            reserved = vote(pending.popleft())
        if not vote(i):
            actions.append((0, 1, old))
            continue
        if mode != "early" and ready:
            old = 1
            reserved = vote(pending.popleft())
            if not reserved and mode == "skip":
                actions.append((0, 1, 1))
                continue
        if reserved:
            # Either one singleton has absorbed a two-point reserve or an earlier
            # contradiction consumed the only possible fault.
            balance = 1
            actions.append((1, 1, old))
        elif vote(i):
            balance = 1
            actions.append((1, 2, old))
        else:
            reserved = True
            actions.append((0, 2, old))
    return actions


def simulate(ticks, truth, rule, error=0):
    if rule == "original":
        return original(ticks, truth, rule, error)
    demand(error >= 0 and len(ticks) == len(truth), "inputs")
    fee = 0

    def vote(index):
        nonlocal fee
        fee += 1
        return bool(truth[index]) ^ (error == fee)

    steps = choose(ticks, rule, vote)
    demand(fee >= error and fee == sum(a + b for _, a, b in steps), "cost")
    return fee, steps


def compare(raw, old, rules):
    data = panel(raw, old, policies=rules, simulate=simulate)
    before = data["original"]
    for status in data["methods"].values():
        price = status["risk"]["single"]
        status["strict_saving"] = status["candidate"] and price["votes"] < before
    _, _, _, parts = partition(raw)
    groups, _ = routes(raw, parts, "started", old["size"])
    different = dict.fromkeys(rules, 0)
    for (records, _, _), ticks in zip(groups, timelines(raw, parts), strict=True):
        truth = [r[0] for r in records]
        base = [x[0] for x in original(ticks, truth, "original")[1]]
        for mode in rules:
            steps = simulate(ticks, truth, mode)[1]
            different[mode] += sum(a != row[0] for a, row in zip(base, steps, strict=True))
    for mode in rules:
        if not mode.startswith("skip-"):
            demand(not different[mode], "clean actions")
    return dict(**data, changed=different)


def verify_plan():
    root = ROOT / "research"
    demand(
        digest(root / "PAIRED_RECEIPT_PROTOCOL.md") == PLAN
        and digest(root / "evidence/deferred-check.json") == PARENT,
        "inputs",
    )
    return json.loads((root / "evidence/deferred-check.json").read_bytes())


def score(folder):
    reference = verify_plan()
    prior = ROOT / "research/evidence/qualified-check.json"
    demand(digest(prior) == reference["parent"], "panel binding")
    report = json.loads(prior.read_bytes())
    tables = {}
    for name, meta in report["trace"]["trials"].items():
        raw = read_part(folder / (name + ".bin.gz"), meta)
        demand((raw[:, 0] < 2).all(), "layout")
        tables[name] = {}
        for j, arm in enumerate(ARMS):
            observed = compare(raw[raw[:, 0] == j], report["trials"][name][arm], RULES)
            previous = observed["methods"]["original"]
            demand(
                {k: v for k, v in previous.items() if k != "strict_saving"}
                == reference["panels"][name][arm]["methods"]["original"],
                "baseline",
            )
            tables[name][arm] = observed
            print(
                name,
                arm,
                observed["original"],
                observed["methods"][PRIMARY]["risk"]["single"]["votes"],
                flush=True,
            )
    return dict(
        schema="tfcd.paired-receipt.v1", protocol=PLAN, parent=PARENT, primary=PRIMARY, panels=tables
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "output")
    write(args.output, score(args.folder))
