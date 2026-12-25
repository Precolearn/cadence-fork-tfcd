"""Rebuild the information sets and explicitly branch on all post-action receipts."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_borrow_credit import branches
from check_qualified_check import offers
from check_query_cost import prepare
from check_settled_credit import account, recount
from check_validity import ROOT, require, sha

PLAN = "597e596b2447579bcd60a08cdd938ba048bac4d08e9f9d3ebd17411fcc057513"
PREVIOUS = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
RULES = ["always", "shadow", "zero", "safe1", "naive1", "safe2", "naive2", "before"]


def recover(issued, success):
    return bool(issued) == bool(success)


def worlds(name, items):
    if name == "before":
        return branches("any", items)
    if name == "shadow":
        observations = tuple((key, recover(0, not good)) for key, good in items)
        return [
            tuple((int(take and cost == 0), cost) for take, cost in option)
            for option in branches("any", observations)
        ]
    if name in ("always", "zero"):
        return [tuple((int(name == "always"), 0) for _ in items)]
    allowance = int(name[-1])
    protect = name.startswith("safe")

    def visit(i, issued, claims, bad):
        sure = sum(pair == (True, True) for pair in claims)
        unsure = sum(pair == (True,) for pair in claims)
        clash = any(len(pair) == 2 and pair[0] != pair[1] for pair in claims)
        amount = allowance + 2 * (sure + unsure) - len(claims)
        if protect and not clash and unsure:
            amount -= 2
        require(amount >= 0, "credit")
        if i == len(items) or not amount:
            yield issued + ((0, 0),) * (len(items) - i)
            return
        success = bool(items[i][1])
        # The actor has chosen C before any of the following replies can arrive.
        for result in (success,) if bad else (success, not success):
            mistake = bad or result != success
            again = protect and result and not clash and not unsure and amount < 3
            second = ((success,) if mistake else (success, not success)) if again else (None,)
            for check in second:
                ballot = (recover(1, result),)
                if check is not None:
                    ballot = (*ballot, recover(1, check))
                used = mistake or (check is not None and check != success)
                yield from visit(i + 1, (*issued, (1, len(ballot))), [*claims, ballot], used)

    options = list(visit(0, (), [], False))
    require(len(options) == 1 + sum(k for _, k in options[0]), "fault count")
    return options


def bound(paths):
    """Build arrays from leaves to root. A state receives one additional slot per future step."""
    roots = set()
    down = defaultdict(set)
    by_key = Counter()
    net = Counter()
    length = 0
    for path in paths:
        prev = b""
        length = max(length, len(path))
        for key, delta in path:
            state = prev + bytes([key])
            if prev:
                down[prev].add(state)
            else:
                roots.add(state)
            by_key[key] += delta
            net[state] += delta
            prev = state + bytes([int(delta > 0)])
    dp = {}
    for state in sorted(net, key=len, reverse=True):
        plus = down[state + b"\x01"]
        minus = down[state + b"\x00"]

        def later(rows, limit, table=dp):
            return sum(table[child][min(limit, len(table[child]) - 1)] for child in rows)

        width = length - len(state) // 2
        values = []
        for room in range(width + 1):
            skip = later(plus, room) + later(minus, room)
            if room > 0:
                borrow = net[state] + later(plus, room + 1) + later(minus, room - 1)
                skip = max(skip, borrow)
            values.append(skip)
        dp[state] = values
    return dict(
        keys=sum((+by_key).values()),
        nodes=len(dp),
        depth=length,
        history=[sum(dp[v][min(k, length)] for v in roots) for k in (0, 1, 2, length)],
    )


def personal(routes, name, count):
    scores = [0] * count
    least = [0] * count
    loss = [0] * count
    for path in routes:
        if path[0][2] != 3:
            continue
        items = tuple((e[0], e[5] > 0) for e in path)
        totals = [account(path, o)[1] for o in worlds(name, items)]
        for who in {e[4] for e in path}:
            ordinary = totals[0][160 + who]
            minimum = min(row[160 + who] for row in totals)
            scores[who] += ordinary
            least[who] += minimum
            loss[who] = max(loss[who], ordinary - minimum)
    return dict(clean=scores, single=[a - b for a, b in zip(scores, loss, strict=True)], stream=least)


def audit(rows, meta):
    size = meta["population"]
    a, b = meta["draws"]
    offset = meta["origin"]
    events = prepare(rows, draws=range(a - offset, b - offset + 1))
    goal = sum(v[5] for v in events if v[2] == 3)
    buckets = defaultdict(dict)
    for raw, record in zip(rows, events, strict=True):
        key = raw[1:6]
        time = int.from_bytes(raw[7:9], "big")
        require(time not in buckets[key] and 0 <= record[4] < size, "path")
        buckets[key][time] = record
    runs = []
    for bucket in buckets.values():
        offered = list(offers([bucket[t] for t in sorted(bucket)], "started"))
        if offered:
            runs.append(offered)
    limits = bound([[(e[0], e[5]) for e in path] for path in runs if path[0][2] == 3])
    summary = {}
    for rule in RULES:
        status = recount(runs, goal, len(rows), rule, branches=worlds)
        owners = personal(runs, rule, size)
        for level, subjects in owners.items():
            status["risk"][level].update(protected=sum(v >= 0 for v in subjects), minimum=min(subjects))
        summary[rule] = dict(**status, individual=owners)
    return dict(size=size, events=len(rows), required=goal, upper=limits, methods=summary)


def verify(folder, report):
    research = ROOT / "research"
    prior = research / "evidence/qualified-check.json"
    require(sha(research / "AFTER_ACTION_PROTOCOL.md") == PLAN and sha(prior) == PREVIOUS, "source")
    tables = {}
    events = 0
    for name, meta in json.loads(prior.read_bytes())["trace"]["trials"].items():
        with gzip.open(folder / (name + ".bin.gz"), "rb") as f:
            raw = f.read(19 * meta["events"] + 1)
        require(
            len(raw) == 19 * meta["events"] and hashlib.sha256(raw).hexdigest() == meta["disputes"],
            "payload",
        )
        split = [[], []]
        for t in range(0, len(raw), 19):
            split[raw[t]].append(raw[t : t + 19])
        tables[name] = {
            arm: audit(rows, meta) for arm, rows in zip(("native", "dual64"), split, strict=True)
        }
        events += sum(map(len, split))
        print(name, "recounted", flush=True)
    require(events == 114035 and len(tables) == 6, "panels")
    require(
        json.loads(report.read_bytes())
        == dict(schema="tfcd.after-action.v1", protocol=PLAN, parent=PREVIOUS, panels=tables),
        "summary",
    )
    print(
        "Verified post-action timing, one-fault branches and information bounds on", events, "disputes."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
