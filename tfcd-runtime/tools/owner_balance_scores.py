"""Restrict a receipt to one anonymous receiver while keeping admission fixed."""

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import numpy as np
from deferred_check_scores import ARMS, ROOT, members, partition, read_part, routes, tally
from fault_eval import demand
from identity_cost_scores import cut

from tfcd.artifacts import digest, write

PLAN = "7217ae752484d1383fd9842db5708342b1a7dff41ae4504d741df5447d3795d1"
PARENT = "98ee989e5f9ee9382394a371d35f4f13b7bed6cffd2b4818f0b62bb3e2751d98"
SOURCE = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
STYLES = ("pool", "owner", "adjacent", "once")


@dataclass
class Ledger:
    ahead: bool = False
    covered: bool = False
    pending: deque = field(default_factory=deque)

    def step(self, index, ask):
        if self.ahead:
            self.ahead = False
            self.pending.append(index)
            return (1, 0, 0)
        if not ask(index):
            return (0, 1, 0)
        previous = int(not self.covered and bool(self.pending))
        if previous:
            self.covered = ask(self.pending.popleft())
        if self.covered:
            self.ahead = True
            return (1, 1, previous)
        self.ahead = ask(index)
        self.covered = not self.ahead
        return (int(self.ahead), 2, previous)


def simulate(schedule, truth, rule, error=0):
    demand(rule in STYLES and len(truth) == len(schedule) and error >= 0, "schedule")
    accounts = defaultdict(Ledger)
    votes = 0
    picks = []
    previous = -1
    for i, (tick, p) in enumerate(schedule):
        demand(tick > previous, "clock")
        previous = tick
        if rule == "once" or (rule == "adjacent" and i and p != schedule[i - 1][1]):
            accounts.clear()
        ledger = accounts[p if rule == "owner" else None]

        def ask(j, current=i):
            nonlocal votes
            demand(
                j <= current and (j == current or schedule[j][0] < schedule[current][0]), "unavailable"
            )
            votes += 1
            return bool(truth[j]) ^ (votes == error)

        picks.append(ledger.step(i, ask))
    demand(votes >= error and votes == sum(a + b for _, a, b in picks), "receipt")
    return votes, picks


def fee(k):
    demand(k >= 0, "negative")
    r = (k + 1) // 2
    return min(2 * r, r + 2)


def lower(capacities, need, budget):
    """At exact total k find the cheapest split across histories and receivers."""
    demand(need >= 0 and budget >= 0, "target")
    inf = 10**9
    table = np.zeros(1, dtype=np.int64)
    for early, late in capacities:
        demand(min(early, late) >= 0, "capacity")
        nxt = np.full(len(table) + early + late, inf, dtype=np.int64)
        for k in range(early + late + 1):
            col = nxt[k : k + len(table)]
            np.minimum(col, table + fee(k) + fee(max(0, k - late)), out=col)
        table = nxt
    demand(bool(np.all(np.diff(table) >= 0)), "monotone costs")
    return dict(
        limit=len(table) - 1,
        needed=int(table[need]) if need < len(table) else None,
        possible=int(np.searchsorted(table, budget, side="right") - 1),
    )


def schedules(raw, part, origin):
    caps = {rule: Counter() for rule in ("pool", "owner", "once")}
    mirror = [[], []]
    schedules = []
    opportunities = seen = 0
    for identity, group in groupby(range(len(raw)), key=lambda i: bytes(raw[i, 1:6])):
        side, rep, model, _, world = identity
        threshold = cut(side, rep + origin, model)
        ids = list(group)
        keys = [int(part["key"][i]) for i in ids]
        ticks = []
        old = set()
        for i, keep in zip(ids, members(keys, "started"), strict=True):
            t = int(raw[i, 7]) * 256 + int(raw[i, 8])
            p = int(part["p"][i])
            if world >= 2 and t < threshold:
                mirror[world - 2].append((identity[:4], bytes(raw[i, 6:]), keep))
            if not keep:
                continue
            opportunities += 1
            seen += p in old
            old.add(p)
            ticks.append((t, p))
            if world == 3 and part["delta"][i] > 0:
                for name, account in (("pool", None), ("owner", p), ("once", t)):
                    caps[name][(identity, account, t >= threshold)] += 1
        if ticks:
            schedules.append(ticks)
    demand(mirror[0] == mirror[1], "shared prefix")
    weights = {}
    for rule, count in caps.items():
        weights[rule] = [
            (count[a, b, False], count[a, b, True]) for a, b in sorted({(a, b) for a, b, _ in count})
        ]
    return schedules, weights, dict(selected=opportunities, repeated=seen, mirrored=len(mirror[0]))


def coverage(schedule, truth, picks):
    net = Counter()
    low = direct = cross = 0
    last = None
    for (_, person), right, (take, now, _) in zip(schedule, truth, picks, strict=True):
        if take:
            net[person] += 1 if right else -1
            low = min(low, net[person])
            if not now:
                direct += 1
                cross += last != person
            last = person
    return low, direct, cross


def measure(cases, method, unit, size, goal, n, first, prior):
    clean = witness = bad = harm = direct = cross = 0

    def run(schedule, truth, rule, error=0):
        nonlocal clean, witness, bad, harm, direct, cross
        cost, picks = simulate(schedule, truth, rule, error)
        low, free, transfers = coverage(schedule, truth, picks)
        if not error:
            clean = min(clean, low)
            bad += low < 0
            direct += free
            cross += transfers
        witness = min(witness, low)
        harm += low < 0
        return cost, picks

    stats = tally(cases, method, unit, size, goal, n, simulate=run)
    one = stats["risk"]["single"]
    meets = one["passed"] and one["votes"] * 10 <= 9 * first and stats["direct"][0] > stats["direct"][1]
    if method == "pool":
        demand(all(stats[k] == prior[k] for k in stats) and meets == prior["meets"], "paired receipt")
    else:
        demand(witness == 0 and (method == "owner" or cross == 0), "individual prefix")
    return dict(
        **stats,
        meets=meets,
        clean_floor=clean,
        fault_floor=witness,
        harmed_clean_paths=bad,
        harmed_branches=harm,
        direct_uses=direct,
        cross=cross,
        passes=meets and not witness and stats["risk"]["stream"]["gain"] >= goal[190],
    )


def detail(raw, meta, ref, baseline):
    _, _, target, part = partition(raw)
    goal = list(map(int, target))
    size = meta["population"]
    runs, cover = routes(raw, part, "started", size)
    demand(
        cover == ref["methods"]["started"]["coverage"] and min(cover["cells"] + cover["people"]) > 0,
        "admission",
    )
    dates, weights, counts = schedules(raw, part, meta["origin"])
    histories = [(*r, s) for r, s in zip(runs, dates, strict=True)]
    required = goal[190]
    demand(required == baseline["required"] and len(raw) == baseline["events"], "reference")
    first = baseline["first"]
    budget = min(len(raw), first * 9 // 10)
    floors = {rule: lower(group, required, budget) for rule, group in weights.items()}
    demand(all(v["limit"] == cover["positive"] for v in floors.values()), "capacity")
    panels = {
        rule: measure(
            histories, rule, part["unit"], size, goal, len(raw), first, baseline["methods"]["replace-1"]
        )
        for rule in STYLES
    }
    for rule, lim in floors.items():
        clean = panels[rule]["risk"]["clean"]
        if clean["gain"] >= required:
            demand(lim["needed"] <= clean["votes"], "optimism")
    return dict(
        size=size,
        events=len(raw),
        budget=budget,
        required=required,
        counts=counts,
        floors=floors,
        methods=panels,
    )


def score(folder):
    root = ROOT / "research"
    prior = root / "evidence/paired-receipt.json"
    data = root / "evidence/qualified-check.json"
    demand(
        digest(root / "OWNER_BALANCE_PROTOCOL.md") == PLAN
        and digest(prior) == PARENT
        and digest(data) == SOURCE,
        "study",
    )
    receipt = json.loads(prior.read_bytes())["panels"]
    controls = json.loads(data.read_bytes())
    panels = {}
    for key, meta in controls["trace"]["trials"].items():
        raw = read_part(folder / (key + ".bin.gz"), meta)
        demand(all(raw[:, 0] < 2), "arm")
        panels[key] = {
            name: detail(raw[raw[:, 0] == j], meta, controls["trials"][key][name], receipt[key][name])
            for j, name in enumerate(ARMS)
        }
        print(key, flush=True)
    return dict(
        schema="tfcd.owner-balance.v1",
        protocol=PLAN,
        parent=PARENT,
        source=SOURCE,
        primary="owner",
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "output")
    write(args.output, score(args.folder))
