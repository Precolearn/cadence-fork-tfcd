"""Price checks of the current proposal separately from checking earlier actions."""

import argparse
import json
from collections import Counter, deque
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from fault_eval import demand
from qualified_check_scores import ARMS, ROOT, decide, members, partition, read_part, routes, trace_payoff

from tfcd.artifacts import digest, write

PLAN = "c39901081fb4f95809c46d7c31b9c7881fb821cb22ff3e0e924c1b45606cfae1"
PARENT = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
METHODS = ("original", *(f"{style}-{d}" for d in (1, 4, 8, 32) for style in ("retry", "wait")))
SCALES = ("clean", "single", "stream")


def choose(times, method, reply):
    """Only the callback can look up an outcome. A pending record is an index, never a label."""
    demand(method in METHODS, "unknown method")
    stale = deque()
    delay = 0 if method == "original" else int(method.split("-")[1])
    exhausted = False
    balance = 0
    actions = []

    def ask(index):
        nonlocal exhausted
        if not reply(index):
            return 0, 1
        if exhausted:
            return 1, 1
        if reply(index):
            return 1, 2
        exhausted = True
        return 0, 2

    for i, t in enumerate(times):
        demand(t >= 0 and (i == 0 or t > times[i - 1]), "clock")
        current = previous = 0
        if delay and not balance and stale and t - times[stale[0]] >= delay:
            old = stale.popleft()
            confirmed, previous = ask(old)
            balance += 2 * confirmed
        if balance:
            use = 1
            balance -= 1
            stale.append(i)
        elif previous and method.startswith("wait-"):
            use = 0
        else:
            use, current = ask(i)
            balance += use
        actions.append((use, current, previous))
    return actions


def play(times, truth, method, error=0):
    demand(error >= 0 and len(truth) == len(times), "input")
    paid = 0

    def vote(i):
        nonlocal paid
        paid += 1
        return bool(truth[i]) ^ (paid == error)

    actions = choose(times, method, vote)
    demand(paid >= error and paid == sum(now + late for _, now, late in actions), "cost")
    return paid, actions


def bounds(capacities, required):
    ordered = sorted(capacities, reverse=True)
    if required <= 0:
        return 0
    for k, potential in enumerate(ordered, 1):
        required -= potential
        if required <= 0:
            return k
    raise ValueError("unattainable target")


def timelines(raw, part):
    for _, ids in groupby(range(len(raw)), key=lambda i: bytes(raw[i, 1:6])):
        ids = list(ids)
        codes = [int(part["key"][i]) for i in ids]
        ticks = [
            256 * int(raw[i, 7]) + int(raw[i, 8])
            for i, keep in zip(ids, members(codes, "started"), strict=True)
            if keep
        ]
        if ticks:
            yield ticks


def costs(records):
    now = sum(a for _, a, _ in records)
    old = sum(b for _, _, b in records)
    return [now, old, now + old, sum(bool(a) for _, a, _ in records), sum(bool(b) for _, _, b in records)]


def tally(cases, method, unit, size, needed, events, *, simulate=play):
    totals = Counter()
    one = Counter()
    each = Counter()
    bill = [0] * 5
    extra = [0] * 5
    multiple = [0] * 5
    wins = losses = variants = worst_step = 0
    for changes, back, keys, times in cases:
        truth = [v for v, _ in changes]
        n, base = simulate(times, truth, method)
        if method == "original":
            demand(
                (n, [(u, a) for u, a, _ in base])
                == decide(tuple(zip(keys, truth, strict=True)), "started"),
                "schedule",
            )
        if back:
            for good, (used, now, _) in zip(truth, base, strict=True):
                if used and not now:
                    wins += int(good)
                    losses += int(not good)
        fee = costs(base)
        loss = Counter()
        peak = fee.copy()
        for error in range(n + 1):
            path = base if not error else simulate(times, truth, method, error)[1]
            variants += 1
            worst_step = max(worst_step, max(a + b for _, a, b in path))
            floor, v = trace_payoff(changes, [(u, a) for u, a, _ in path])
            demand(floor == 0, "unsafe prefix")
            if not error:
                ordinary = v
                totals.update(v)
            else:
                for j, x in enumerate(costs(path)):
                    peak[j] = max(peak[j], x)
                for col in ordinary.keys() | v.keys():
                    loss[col] = max(loss[col], ordinary[col] - v[col])
        for col, z in loss.items():
            one[col] = max(one[col], z)
        each.update(loss)
        for i, q in enumerate(fee):
            bill[i] += q
            extra[i] = max(extra[i], peak[i] - q)
            multiple[i] += peak[i]
    risk = {}
    for scale, damage, price in zip(
        SCALES,
        (Counter(), one, each),
        (bill, [x + y for x, y in zip(bill, extra, strict=True)], multiple),
        strict=True,
    ):
        score = [totals[i] - damage[i] for i in range(192)]
        subjects = score[160 : 160 + size]
        cells = sum(all(score[j] >= needed[j] for j in range(i, i + 5)) for i in range(0, 160, 5))
        gap = Fraction(score[191], unit)
        meet = cells == 32 and min(subjects) >= 0 and score[190] >= needed[190] and gap > 0
        risk[scale] = dict(
            now=price[0],
            past=price[1],
            votes=price[2],
            present_checks=price[3],
            past_checks=price[4],
            gain=score[190],
            cells=cells,
            minimum=min(subjects),
            protected=sum(q >= 0 for q in subjects),
            above=[gap.numerator, gap.denominator],
            prefix=0,
            score=meet,
            passed=meet and price[2] <= events,
        )
    return dict(direct=[wins, losses], branches=variants, max_per_step=worst_step, risk=risk)


def panel(raw, old, *, policies=METHODS, simulate=play):
    _, _, target, part = partition(raw)
    goals = list(map(int, target))
    size = old["size"]
    histories, cover = routes(raw, part, "started", size)
    cases = [(*entry, times) for entry, times in zip(histories, timelines(raw, part), strict=True)]
    required = goals[190]
    demand(required == old["required"] and len(raw) == old["events"], "targets")
    prior = old["methods"]["started"]
    demand(cover == prior["coverage"] and min(cover["people"] + cover["cells"]) > 0, "coverage")
    capacities = []
    same = 0
    for changes, back, _, ticks in cases:
        bits = [q for q, _ in changes]
        if back:
            capacities.append(sum(bits))
        net = 0
        for truth, (use, _, _) in zip(bits, play(ticks, bits, "original")[1], strict=True):
            if use:
                same += int(net == 0)
                net += 1 if truth else -1
    minimum = bounds(capacities, required)
    ref = old["methods"]["first"]["risk"]["single"]["votes"]
    before = prior["risk"]["single"]["votes"]
    methods = {}
    for mode in policies:
        stats = tally(cases, mode, part["unit"], size, goals, len(raw), simulate=simulate)
        if mode == "original":
            for scale, v in stats["risk"].items():
                demand(
                    all(v[j] == x for j, x in prior["risk"][scale].items() if j != "peak"), "replication"
                )
            demand(
                stats["direct"] == prior["return_direct"]
                and stats["risk"]["clean"]["present_checks"] >= same,
                "original",
            )
        r = stats["risk"]["single"]
        if stats["risk"]["clean"]["gain"] >= required:
            demand(stats["risk"]["clean"]["now"] >= 2 * minimum, "first use")
        passes = r["passed"] and 10 * r["votes"] <= 9 * ref and stats["direct"][0] > stats["direct"][1]
        methods[mode] = dict(**stats, meets=passes, candidate=passes and r["now"] < before)
    demand(methods["original"]["meets"] == old["passed"], "acceptance")
    return dict(
        required=required,
        events=len(raw),
        size=size,
        first=ref,
        original=before,
        starts=minimum,
        same_actions=same,
        capacity=sum(capacities),
        methods=methods,
    )


def score(folder):
    root = ROOT / "research"
    prior = root / "evidence/qualified-check.json"
    demand(digest(root / "DEFERRED_CHECK_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "bindings")
    old = json.loads(prior.read_bytes())
    results = {}
    for tag, ref in old["trace"]["trials"].items():
        raw = read_part(folder / (tag + ".bin.gz"), ref)
        demand((raw[:, 0] < 2).all(), "layout")
        results[tag] = {}
        for j, name in enumerate(ARMS):
            row = panel(raw[raw[:, 0] == j], old["trials"][tag][name])
            results[tag][name] = row
            print(
                tag,
                name,
                row["starts"],
                [k for k, r in row["methods"].items() if r["candidate"]],
                flush=True,
            )
    return dict(schema="tfcd.deferred-check.v1", protocol=PLAN, parent=PARENT, panels=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    demand(not a.output.exists(), "destination")
    write(a.output, score(a.folder))
