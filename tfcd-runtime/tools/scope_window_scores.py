"""Supply the true onset to an offline auditor and bound what 42 labels can identify."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cohort_alarm_scores import GROUPS, SEEDS, draw, population, variants
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "e559ff6de8e86417aa7e0701b0fb349683d9121b3b6560811339d189e272afe7"
PARENT = "50cc35f846a8d0e008cc3be7aa0f98463fdbacbf0cbe2dae90c9881f09f6eb67"
BUDGETS = (0, 1, 2, 4, 6, 8, 12)
CASES = ("both", "all", "partial", "neither")


def compare(people, opposed, size, m, budgets=BUDGETS):
    """All against any fixed subset. Witness bits mean disagreement with the old direction."""
    demand(0 <= m < size and len(people) == len(opposed) > 0, "window")
    count = [0] * size
    errors = [0] * size
    first = [0] * len(budgets)
    n = len(people)
    for t, (p, wrong) in enumerate(zip(people, opposed, strict=True), 1):
        demand(0 <= p < size and wrong in (0, 1), "owner or bit")
        count[p] += 1
        errors[p] += wrong
        distance = t - sum(sorted(count, reverse=True)[:m])
        for i, b in enumerate(budgets):
            if not first[i] and distance > 2 * b:
                first[i] = t
    corrected = sorted((max(0, 2 * e - k) for e, k in zip(errors, count, strict=True)), reverse=True)
    g = n - sum(errors)
    partial = sum(errors) - sum(corrected[:m])
    chosen = set(sorted(range(size), key=lambda p: -count[p])[:m])
    remainder = [i for i, p in enumerate(people) if p not in chosen]
    demand(len(remainder) == distance and g + partial >= distance, "triangle")
    witness = [int(p in chosen) for p in people]
    for i in remainder[: distance // 2]:
        witness[i] = 1
    match = "".join(map(str, witness))
    return [distance, partial, first, match]


def window(people, opposed, size):
    return [
        len(set(people)),
        len(people) - sum(opposed),
        *[compare(people, opposed, size, m) for m in (size // 2, size - 1)],
    ]


def summary(rows, index, b):
    counts = Counter()
    for r in rows:
        _, _, _, g, *hypotheses = r
        d, p, _, _ = hypotheses[index]
        counts["separate"] += int(d > 2 * b)
        counts[CASES[2 * int(g > b) + int(p > b)]] += 1
    return [counts[k] for k in ("separate", *CASES)]


def score(har):
    src = ROOT / "research/evidence/cohort-alarm.json"
    demand(
        digest(ROOT / "research/SCOPE_WINDOW_PROTOCOL.md") == PLAN and digest(src) == PARENT, "provenance"
    )
    old = json.loads(src.read_bytes())
    demand(digest(har) == old["har"], "input")
    groups = population(har)
    panels = {}
    for tag, name in enumerate(GROUPS):
        size = len(set(groups[tag][2]))
        rows = [[], []]
        for s in SEEDS:
            for idx in range(20):
                package, cuts = draw(groups, s + idx)
                x, y, owners, order = package[tag]
                line, _ = variants(*package[1 - tag][:2], x)
                cal = sum(a == int(v) for a, v in zip(line[:36], y[24:60], strict=True))
                armed = int(cal >= 24 and 3 <= sum(line[:36]) <= 33)
                source = old["cells"][f"{s}/{name}/all"]["pairs"][idx]
                demand(cuts == source[0] and [armed, cal] == source[3][:2], "same stream")
                keys = sorted(order)
                for k, t in enumerate(cuts):
                    # XOR both the old direction and the all-switch truth on returns.
                    before = [line[j - 24] ^ (k % 2) for j in range(t, t + 42)]
                    after = [int(v) ^ (1 - k % 2) for v in y[t : t + 42]]
                    opposed = [int(v != a) for v, a in zip(before, after, strict=True)]
                    who = [keys.index(p) for p in owners[t : t + 42]]
                    rows[k % 2].append([t, armed, *window(who, opposed, size)])
        for label, panel in zip(("out", "back"), rows, strict=True):
            results = [[summary(panel, m, b) for b in BUDGETS] for m in range(2)]
            panels[f"{name}/{label}"] = dict(rows=panel, summary=results)
            print(name, label, results[0], flush=True)
    return dict(
        schema="tfcd.scope-window.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        budgets=list(BUDGETS),
        columns=["separate", *CASES],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
