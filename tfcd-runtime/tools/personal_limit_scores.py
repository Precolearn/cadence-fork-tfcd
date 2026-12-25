"""Check if one raw report can cause more than one lost answer for the same recipient."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from deferred_check_scores import ARMS, partition, read_part, routes, tally
from fault_eval import demand
from owner_balance_scores import schedules
from paired_receipt_scores import simulate as paired
from paired_replay_eval import SETS
from personal_limit_eval import PARENT, PLAN, ROOT, SHA, SOURCE
from qualified_check_scores import members, report

from tfcd.artifacts import digest, write

PRIOR = "c5423f4907b0f888b51fc80ad2fe44e2cb401f1b84679a67ed62f73b66b79940"
OLD = "98ee989e5f9ee9382394a371d35f4f13b7bed6cffd2b4818f0b62bb3e2751d98"
LOG = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
LIMIT = {"all": None, "two": 2, "one": 1, "zero": 0, "stay": 1}
TESTS = ("paired", *LIMIT)


@dataclass
class Account:
    # Value before the two-point deduction. An unanswered question costs one.
    value: int = 0
    unconfirmed: bool = False

    def minimum(self, exposed, add=0, corrected=0):
        risk = not exposed and (self.unconfirmed or add or corrected)
        return self.value + add + 2 * corrected - 2 * int(bool(risk))


def choose(schedule, rule, ask, *, allow=None):
    demand(rule in LIMIT, "method")
    limit = LIMIT[rule]
    total = Account()
    people = defaultdict(Account)
    exposed = False
    waiting = []
    picks = []
    for j, (t, person) in enumerate(schedule):
        demand(t >= 60 and (not j or schedule[j - 1][0] < t), "clock")
        who = people[person]
        room = total.minimum(exposed) > 0
        if (
            room
            and (limit is None or who.minimum(exposed) > -limit)
            and (allow is None or allow(tuple(picks)))
        ):
            total.value -= 1
            who.value -= 1
            waiting.append(j)
            picks.append((1, 0, 0))
            continue
        if rule == "stay" and room:
            picks.append((0, 0, 0))
            continue
        if not ask(j):
            picks.append((0, 1, 0))
            continue

        def enough(past=None, current=person, account=who, known=exposed):
            both = total.minimum(known, 1, int(past is not None))
            own = account.minimum(known, 1, int(past is not None and schedule[past][1] == current))
            return both >= 0 and (limit is None or own >= -limit)

        old = 0
        if not enough():
            earlier = next((i for i in waiting if enough(i)), None)
            if earlier is not None:
                waiting.remove(earlier)
                old = 1
                if ask(earlier):
                    for book in (total, people[schedule[earlier][1]]):
                        book.value += 2
                        book.unconfirmed = True
        if enough():
            for book in (total, who):
                book.value += 1
                book.unconfirmed = True
            picks.append((1, 1, old))
        elif ask(j):
            total.value += 1
            who.value += 1
            picks.append((1, 2, old))
        else:
            exposed = True
            picks.append((0, 2, old))
    return picks


def simulate(schedule, truth, rule, error=0, *, allow=None):
    demand(len(schedule) == len(truth) and error >= 0, "input")
    if rule == "paired":
        return paired([t for t, _ in schedule], truth, "replace-1", error)
    fee = 0

    def ask(i):
        nonlocal fee
        fee += 1
        return bool(truth[i]) ^ (fee == error)

    steps = choose(schedule, rule, ask, allow=allow)
    demand(fee >= error and fee == sum(a + b for _, a, b in steps), "vote")
    return fee, steps


def measure(cases, style, unit, size, goal, n, first, before, *, replay=simulate):
    low = clean = bad = harm = 0
    missed = False

    def run(schedule, truth, rule, error=0):
        nonlocal low, clean, bad, harm, missed
        fee, picks = replay(schedule, truth, rule, error)
        accounts = Counter()
        floor = 0
        for (_, p), right, (use, _, _) in zip(schedule, truth, picks, strict=True):
            if use:
                accounts[p] += 2 * int(right) - 1
                floor = min(floor, accounts[p])
        if not error:
            missed = False
            bad += floor < 0
            clean = min(clean, floor)
        if not missed and floor < 0:
            harm += 1
            missed = True
        low = min(low, floor)
        return fee, picks

    stats = tally(cases, style, unit, size, goal, n, simulate=run)
    limit = LIMIT.get(style)
    demand(limit is None or low >= -limit, "personal limit")
    one = stats["risk"]["single"]
    meets = one["passed"] and 10 * one["votes"] <= 9 * first and stats["direct"][0] > stats["direct"][1]
    return dict(
        **stats,
        meets=meets,
        saves=meets and max(one["votes"], one["now"]) < before,
        clean_floor=clean,
        any_floor=low,
        negative=bad,
        possible=harm,
    )


def attacks(raw, part, origin, groups):
    # Exhaustively locate a single paid vote that takes a clean receiver below zero.
    ids = []
    for key, rows in groupby(range(len(raw)), key=lambda i: bytes(raw[i, 1:6])):
        if any(members([int(part["key"][i]) for i in rows], "started")):
            ids.append([key[0], key[1] + origin, key[2], key[3]])

    def net(schedule, truth, actions):
        scores = Counter()
        for (_, p), right, (take, _, _) in zip(schedule, truth, actions, strict=True):
            scores[p] += take * (2 * int(right) - 1)
        return scores

    totals = Counter()
    cases = []
    for label, entry in zip(ids, groups, strict=True):
        events, back, keys, schedule = entry
        if not back:
            continue
        truth = [q[0] for q in events]
        n, picks = simulate(schedule, truth, "paired")
        scores = net(schedule, truth, picks)
        cases.append((label, schedule, truth, keys, n, picks, scores))
        totals.update(scores)
    out = []
    for label, schedule, truth, keys, n, base, scores in cases:
        for pos in range(1, n + 1):
            _, alt = simulate(schedule, truth, "paired", pos)
            local = net(schedule, truth, alt)
            for p in sorted(scores):
                final = totals[p] - scores[p] + local[p]
                if totals[p] >= 0 > final:
                    data = [
                        [t, k, who, int(y), *clean, *bad]
                        for (t, who), k, y, clean, bad in zip(
                            schedule, keys, truth, base, alt, strict=True
                        )
                    ]
                    out.append(
                        dict(path=label, person=p, fee=pos, clean=totals[p], final=final, steps=data)
                    )
    return out


def detail(raw, meta, ref, base):
    _, _, needed, part = partition(raw)
    size = meta["population"]
    histories, cover = routes(raw, part, "started", size)
    dates, _, _ = schedules(raw, part, meta["origin"])
    groups = [(*h, t) for h, t in zip(histories, dates, strict=True)]
    old = ref["methods"]["started"]
    demand(min(cover["people"] + cover["cells"]) > 0 and cover == old["coverage"], "admissions")
    first = ref["methods"]["first"]["risk"]["single"]["votes"]
    before = old["risk"]["single"]["votes"]
    target = list(map(int, needed))
    table = {
        name: measure(groups, name, part["unit"], size, target, len(raw), first, before) for name in TESTS
    }
    previous = table["paired"]
    if base:
        saved = base["methods"]["replace-1"]
        demand(
            all(saved[k] == previous[k] for k in ("risk", "branches", "meets", "direct"))
            and base["original"] == before
            and base["first"] == first,
            "reference",
        )
    witness = (
        attacks(raw, part, meta["origin"], groups) if previous["risk"]["single"]["minimum"] < 0 else []
    )
    return dict(
        size=size,
        events=len(raw),
        paths=len(groups),
        first=first,
        original=before,
        required=target[190],
        methods=table,
        attacks=witness,
    )


def score(qualified, replay, extra):
    root = ROOT / "research"
    inputs = {
        k: root / "evidence" / (k + ".json")
        for k in ("qualified-check", "paired-replay", "owner-balance", "paired-receipt")
    }
    demand(
        [digest(x) for x in inputs.values()] == [LOG, PRIOR, PARENT, OLD]
        and digest(root / "PERSONAL_LIMIT_PROTOCOL.md") == PLAN,
        "study",
    )
    prior, again, _, initial = (json.loads(x.read_bytes()) for x in inputs.values())
    stamp = json.loads((extra / "trace.json").read_bytes())
    demand(
        stamp == dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=stamp["trials"])
        and set(stamp["trials"]) == {s + "-441" for s in SETS},
        "new data",
    )
    results = {}
    for folder, study in ((qualified, prior["trace"]), (replay, again["trace"]), (extra, stamp)):
        for name, meta in study["trials"].items():
            demand(name not in results, "overlap")
            if folder == extra:
                demand(
                    meta["draws"] == [441, 464]
                    and meta["origin"] == 432
                    and meta["population"] == (21 if "-new-" in name else 30)
                    and meta["streams"] == 15360
                    and meta["ticks"] == 10444800,
                    "settings",
                )
            data = read_part(folder / (name + ".bin.gz"), meta)
            demand((data[:, 0] < 2).all(), "arms")
            panel = {}
            for k, arm in enumerate(ARMS):
                rows = data[data[:, 0] == k]
                if folder == qualified:
                    ref = prior["trials"][name][arm]
                    base = initial["panels"][name][arm]
                else:
                    ref = report(rows, meta["population"])
                    base = again["panels"].get(name, {}).get(arm)
                result = detail(rows, meta, ref, base)
                one = result["methods"]["one"]
                print(
                    name,
                    arm,
                    one["meets"],
                    one["saves"],
                    one["risk"]["single"]["votes"],
                    one["possible"],
                    flush=True,
                )
                panel[arm] = result
            results[name] = panel
    demand(len(results) == 21, "population")
    return dict(
        schema="tfcd.personal-limit.v1",
        protocol=PLAN,
        parent=PARENT,
        prior=PRIOR,
        primary="one",
        trace=stamp,
        panels=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("qualified", "replay", "extra", "out"):
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    demand(not args.out.exists(), "destination")
    write(args.out, score(args.qualified, args.replay, args.extra))
