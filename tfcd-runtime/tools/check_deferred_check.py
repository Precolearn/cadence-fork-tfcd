"""Enumerate receipts and rebuild outstanding, paid and confirmed actions from their timestamps."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_qualified_check import offers
from check_query_cost import prepare
from check_settled_credit import recount
from check_validity import ROOT, require, sha

PLAN = "c39901081fb4f95809c46d7c31b9c7881fb821cb22ff3e0e924c1b45606cfae1"
PREVIOUS = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
STYLES = [
    "original",
    "retry-1",
    "wait-1",
    "retry-4",
    "wait-4",
    "retry-8",
    "wait-8",
    "retry-32",
    "wait-32",
]


def outcomes(truth, wrong, known):
    for a in (truth,) if wrong else (truth, not truth):
        if not a or known:
            yield a, 1, wrong or a != truth, known
        else:
            for b in (truth,) if wrong or a != truth else (truth, not truth):
                yield b, 2, wrong or a != truth or b != truth, not b


def histories(method, run):
    ticks = [x[0] for x in run]
    lag = int(method.split("-")[-1]) if method != "original" else None

    def walk(i, steps, checked, wins, wrong, known):
        if i == len(run):
            yield steps
            return
        loans = {j for j, (take, _, _, _) in enumerate(steps) if take}
        room = 2 * len(wins) - len(loans)
        require(room >= 0, "budget")
        for j in wins:
            require(run[j][1], "invalid receipt")
        eligible = [] if lag is None else sorted(j for j in loans - checked if ticks[i] - ticks[j] >= lag)
        if room or not eligible:
            past = [(False, 0, wrong, known)]
            prior = None
        else:
            prior = eligible[0]
            past = outcomes(run[prior][1], wrong, known)
        for old, bill, err, conflict in past:
            seen = checked | {prior} if bill else checked
            good = wins | {prior} if old else wins
            if len(good) * 2 > len(loans) or (bill and method.startswith("wait-")):
                move = int(len(good) * 2 > len(loans))
                yield from walk(i + 1, (*steps, (move, 0, bill, prior)), seen, good, err, conflict)
            else:
                for now, fee, off, found in outcomes(run[i][1], err, conflict):
                    yield from walk(
                        i + 1,
                        (*steps, (int(now), fee, bill, prior)),
                        seen | {i},
                        good | {i} if now else good,
                        off,
                        found,
                    )

    return list(walk(0, (), set(), set(), False, False))


def price(path):
    a = sum(q[1] for q in path)
    b = sum(q[2] for q in path)
    return [a, b, sum(q[1] > 0 for q in path), sum(q[2] > 0 for q in path)]


def align(path):
    # Recount expects the total bill next to the action it describes, not the payment date.
    by_action = [[move, cost] for move, cost, _, _ in path]
    for _, _, paid, j in path:
        if paid:
            require(by_action[j] == [1, 0], "double collection")
            by_action[j][1] = paid
    return by_action


def verify_style(style, routes, goal, available, size, first, original, *, branch=histories):
    clean = Counter()
    largest = Counter()
    all_bad = Counter()
    peak = visits = 0
    support = [0, 0]
    totals, hit, combined = Counter(), Counter(), Counter()

    def options(method, items):
        nonlocal visits, peak
        current = [e for e, _ in items]
        run = [(e[0], won) for e, won in items]
        variants = branch(method, run)
        visits += len(variants)
        fees = [price(w) for w in variants]
        require(len(fees) == sum(fees[0][:2]) + 1, "branches")
        for i, col in enumerate(zip(*fees, strict=True)):
            clean[i] += col[0]
            largest[i] = max(largest[i], max(col) - col[0])
            all_bad[i] += max(col)
        peak = max(peak, max(p + q for w in variants for _, p, q, _ in w))
        if current[0][2] == 3:
            by_person = []
            for variant in variants:
                points = Counter()
                for event, action in zip(current, variant, strict=True):
                    if action[0]:
                        points[event[4]] += event[5]
                by_person.append(points)
            totals.update(by_person[0])
            for person in {entry[4] for entry in current}:
                decline = by_person[0][person] - min(q[person] for q in by_person)
                hit[person] = max(hit[person], decline)
                combined[person] += decline
            for (_, win), (take, ask, _, _) in zip(run, variants[0], strict=True):
                if take and not ask:
                    support[int(not win)] += 1
        return [align(v) for v in variants]

    # Recount forwards the first, unscored field to the branching function.
    visible = ([(e, *e[1:]) for e in path] for path in routes)
    stats = recount(visible, goal, available, style, branches=options)
    require(stats["violating_paths"] == 0, "negative balance")
    for level, bill in (("clean", clean), ("single", clean + largest), ("stream", all_bad)):
        v = stats["risk"][level]
        del v["peak"]
        v.update(
            now=bill[0],
            past=bill[1],
            present_checks=bill[2],
            past_checks=bill[3],
            protected=v["protected"] - (30 - size),
        )
        penalty = {"clean": Counter(), "single": hit, "stream": combined}[level]
        recipients = [totals[j] - penalty[j] for j in range(size)]
        v["minimum"] = min(recipients)
        require(v["protected"] == sum(x >= 0 for x in recipients), "owners")
    r = stats["risk"]["single"]
    passes = r["passed"] and r["votes"] * 10 <= first * 9 and support[0] > support[1]
    return dict(
        direct=support,
        branches=visits,
        max_per_step=peak,
        risk=stats["risk"],
        meets=passes,
        candidate=passes and r["now"] < original,
    )


def audit(rows, meta, baseline, *, policies=STYLES, branch=histories):
    size = meta["population"]
    lo, hi = (v - meta["origin"] for v in meta["draws"])
    events = prepare(rows, draws=range(lo, hi + 1))
    goal = sum(q[5] for q in events if q[2] == 3)
    by_path = defaultdict(dict)
    for raw, record in zip(rows, events, strict=True):
        tick = int.from_bytes(raw[7:9], "big")
        series = by_path[raw[1:6]]
        require(tick not in series and 0 <= record[4] < size, "timeline")
        series[tick] = (record[0], tick, *record[1:])
    paths = []
    capacity = Counter()
    starts = 0
    for times in by_path.values():
        path = [tuple(e[1:]) for e in offers([times[k] for k in sorted(times)], "started")]
        if path:
            paths.append(path)
            balance = 0
            direct = False
            for e in path:
                if not direct and e[5] < 0:
                    continue
                starts += int(not balance)
                balance += e[5]
                direct = not direct
            if path[0][2] == 3:
                capacity[sum(e[5] == 1 for e in path)] += 1
    need = goal
    minimum = cut = 0
    for k in sorted(capacity, reverse=True):
        if need > 0 and k:
            take = min((need + k - 1) // k, capacity[k])
            cut = k
            minimum += take
            need -= take * k
    require(need <= 0, "impossible")
    if minimum:
        excess = sum(max(0, k - cut) * count for k, count in capacity.items())
        require((minimum - 1) * cut + excess < goal <= minimum * cut + excess, "capacity certificate")
    ref = baseline["methods"]["first"]["risk"]["single"]["votes"]
    budget = baseline["methods"]["started"]["risk"]["single"]["votes"]
    summary = {
        style: verify_style(style, paths, goal, len(rows), size, ref, budget, branch=branch)
        for style in policies
    }
    return dict(
        size=size,
        events=len(rows),
        required=goal,
        original=budget,
        first=ref,
        starts=minimum,
        same_actions=starts,
        capacity=sum(k * v for k, v in capacity.items()),
        methods=summary,
    )


def verify(folder, report):
    root = ROOT / "research"
    prior = root / "evidence/qualified-check.json"
    require(sha(root / "DEFERRED_CHECK_PROTOCOL.md") == PLAN and sha(prior) == PREVIOUS, "source")
    baseline = json.loads(prior.read_bytes())
    expected = {}
    count = 0
    for name, meta in baseline["trace"]["trials"].items():
        with gzip.open(folder / (name + ".bin.gz"), "rb") as file:
            raw = file.read(19 * meta["events"] + 1)
        require(
            len(raw) == 19 * meta["events"] and hashlib.sha256(raw).hexdigest() == meta["disputes"],
            "payload",
        )
        split = [[], []]
        for t in range(0, len(raw), 19):
            split[raw[t]].append(raw[t : t + 19])
        expected[name] = {
            arm: audit(rows, meta, baseline["trials"][name][arm])
            for arm, rows in zip(("native", "dual64"), split, strict=True)
        }
        count += sum(map(len, split))
        print(name, "checked", flush=True)
    require(count == 114035 and len(expected) == 6, "panels")
    require(
        json.loads(report.read_bytes())
        == dict(schema="tfcd.deferred-check.v1", protocol=PLAN, parent=PREVIOUS, panels=expected),
        "summary",
    )
    print("Verified deferred checks, per-vote branches and price bounds on", count, "disputes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
