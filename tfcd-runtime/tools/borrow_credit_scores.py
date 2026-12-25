"""Use a conservative per-stream score balance to decide if a query can be skipped."""

import argparse
import json
from pathlib import Path

import numpy as np
from borrow_credit_eval import PARENT, PROTOCOL, SOURCE
from fault_eval import demand
from settled_credit_scores import ARMS, EVIDENCE, ROOT, assess, evaluate, read_part, schedule, stages

from tfcd.artifacts import digest, write

METHODS = ("am", "any", "actor", "donor", "unanimous", "opposed", "never", "first", "withdraw")


def permits(key, rule):
    """A is bit zero, the donor vote is bit one, the receiver vote is bit two."""
    if rule == "any":
        return True
    if rule == "actor":
        return bool(key & 1)
    if rule == "donor":
        return bool(key & 2)
    if rule == "unanimous":
        return key & 7 == 7
    if rule == "opposed":
        return key & 7 == 3
    if rule == "never":
        return False
    demand(rule in ("am", "withdraw"), "unknown rule")
    return key & 3 == 3


def simulate(observations, rule, error=0):
    """Only the simulator sees the answers. Before each question, decide from the visible prefix."""
    demand(rule in METHODS and error >= 0, "request")
    if rule == "first":
        return schedule([v for _, v in observations], "first", error)
    chosen = []
    balance = paid = 0
    # A disagreement has exhausted the one possible mistake, or the first
    # accepted singleton has already been charged its two-point uncertainty.
    accounted = False
    for key, truth in observations:
        if balance > 0 and permits(key, rule):
            chosen.append((int(rule != "withdraw"), 0))
            balance -= 1
            continue
        paid += 1
        reply = bool(truth) ^ (paid == error)
        if not reply:
            chosen.append((0, 1))
        elif balance == 0 and not accounted:
            paid += 1
            again = bool(truth) ^ (paid == error)
            if again:
                balance += 1
            else:
                accounted = True
            chosen.append((int(again), 2))
        else:
            balance += 1 if accounted else -1
            accounted = True
            chosen.append((1, 1))
    demand(paid >= error, "unreachable error")
    return paid, chosen


def measure(rows):
    data = assess(rows)
    results = {m: evaluate(data, m, simulate=simulate) for m in METHODS}
    main = results["am"]
    base = results["first"]["risk"]["single"]["votes"]
    risk = main["risk"]["single"]
    wins, losses = main["return_direct"]
    demand(all(r["violating_paths"] == 0 for r in results.values()), "prefix loss")
    demand(
        main["risk"]["clean"]["gain"] - results["withdraw"]["risk"]["clean"]["gain"] == wins - losses,
        "blind effect",
    )
    return dict(
        events=data["events"],
        required=data["target"][190],
        methods=results,
        saved=base - risk["votes"],
        passed=risk["passed"] and 10 * risk["votes"] <= 9 * base and wins > losses,
    )


def score(old, mid, recent, last, fifth, sixth, seventh, folder):
    previous = EVIDENCE / "settled-credit.json"
    demand(
        digest(previous) == PARENT and digest(ROOT / "research/BORROW_CREDIT_PROTOCOL.md") == PROTOCOL,
        "source",
    )
    checked = json.loads(previous.read_bytes())
    past = np.vstack([stages(old, mid, recent, last, fifth, sixth), read_part(seventh, checked["trace"])])
    wanted = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[249, 272], [273, 296]], origin=240)
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        trace["selection"] == json.loads((folder / "selection.json").read_bytes()) == wanted, "selection"
    )
    fresh = read_part(folder / "opportunities.bin.gz", trace)
    demand(
        np.all((fresh[:, 2] >= 9) & (fresh[:, 2] < 57))
        and trace["streams"] == 30720
        and trace["ticks"] == 20889600,
        "stored range",
    )
    layouts = {}
    for arm, tag in enumerate(ARMS):
        reports = []
        for n in range(12):
            data, start = (past, 0) if n < 10 else (fresh, 10)
            keep = (data[:, 0] == arm) & ((data[:, 2].astype(int) - 9) // 24 == n - start)
            one = measure(data[keep])
            if n < 10:
                expect = checked["layouts"][tag][n]
                demand(
                    one["events"] == expect["events"]
                    and one["methods"]["first"] == expect["methods"]["first"],
                    "baseline changed",
                )
            reports.append(one)
            print(tag, n, one["saved"], one["passed"], flush=True)
        layouts[tag] = reports
    ok = all(x["passed"] for blocks in layouts.values() for x in blocks[10:])
    return dict(
        schema="tfcd.borrow-credit.v1",
        protocol=PROTOCOL,
        prior=PARENT,
        trace=trace,
        layouts=layouts,
        passed=ok,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "mid", "recent", "last", "fifth", "sixth", "seventh", "folder"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    write(args.folder / "borrow-credit.json", score(**vars(args)))
