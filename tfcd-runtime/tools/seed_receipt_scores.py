"""Separate the value of a certified current answer from later unverified decisions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from fault_eval import demand, save
from frozen_forecasts import FAMILIES, FIRST, ROOT, faults, inputs, propose, records

from tfcd.artifacts import digest

PLAN = "41a35fb5ca137cbae3c70ac64745a11d62b2a02627d574277566214e905b6aef"
PARENT = "9fd7a169a7467f42e6b020651eb0f292f596c41a2b0525fcd1dc486b6b3468ab"
BUDGETS = (0, 1, 2, 4, 8, None)
MODES = ("rolling", "default", "knn48", "front")
VARIANTS = ("late", "stop")
SAME, CHECK, USE, DECLINE = range(4)


def specification():
    for mode in (*MODES, *VARIANTS):
        for budget in BUDGETS:
            if mode in VARIANTS and budget not in (1, 4):
                continue
            yield f"{mode}-{budget if budget is not None else 'all'}", mode, budget


def confirm(ask):
    a = ask()
    b = ask()
    return a if a == b else ask()


def build(y, local, candidate, mode, cap, lie=-1):
    """No answer is used for an unchecked action until the delayed feedback arrives."""
    cash = queries = tickets = 0
    frozen = False
    decisions = []
    actions = []

    def ask(index):
        nonlocal tickets
        tickets += 1
        return y[index] ^ (tickets == lie)

    for t, h in enumerate(local):
        if t >= 5:
            j = t - 5
            if decisions[j] == USE:
                if actions[j] == y[j]:
                    cash += 2
                elif mode == "stop":
                    frozen = True
            if decisions[j] == CHECK and mode == "late":
                cash += int(local[j] != y[j])
        can_pay = cap is None or queries < cap
        if mode == "front":
            kind = CHECK if can_pay else SAME
        elif h == candidate[t]:
            kind = SAME
        elif cash > 0 and not frozen:
            kind = USE
        elif can_pay:
            kind = CHECK
        else:
            kind = DECLINE
        value = h
        if kind == CHECK:
            value = confirm(lambda t=t: ask(t))
            queries += 1
            if value != h and mode != "late":
                cash += 1
        elif kind == USE:
            value = candidate[t]
            cash -= 1
        decisions.append(kind)
        actions.append(value)
    return actions, decisions, tickets


def totals(y, local, default, behaviour):
    actions, kinds, tickets = behaviour
    asks = kinds.count(CHECK)
    demand(tickets in (2 * asks, 2 * asks + int(asks > 0)), "budget")
    direct = won = lost = again = won_again = lost_again = wrong = denied = started = 0
    cash = vs_default = raw = lowest = low_d = low_raw = 0
    score = home = 0
    for i, correct in enumerate(y):
        settled = i - 5
        if settled >= 0 and kinds[settled] == USE and y[settled] != actions[settled]:
            wrong += 1
        ok = actions[i] == correct
        point = int(ok) - (local[i] == correct)
        score += ok
        home += local[i] == correct
        cash += point
        vs_default += int(ok) - (default[i] == correct)
        if kinds[i] == CHECK:
            demand(ok, "uncertified answer")
            direct += point
        elif kinds[i] == USE:
            demand(point != 0, "redundant borrow")
            won += ok
            lost += not ok
            if wrong:
                again += 1
                won_again += ok
                lost_again += not ok
            if denied:
                started = 1
            raw += point
        else:
            demand(not point, "unexpected deviation")
            denied += kinds[i] == DECLINE
        low_raw = min(low_raw, raw)
        lowest = min(lowest, cash)
        low_d = min(low_d, vs_default)
    demand(lowest == 0 and cash == direct + won - lost and score == home + cash, "overdraft")
    return dict(
        score=score,
        checked=asks,
        active=int(asks > 0),
        worst=2 * asks + int(asks > 0),
        paths=2 * asks + 1,
        direct=direct,
        paid_only=home + direct,
        net=raw,
        adjusted=home + raw,
        won=won,
        lost=lost,
        reused=again,
        won_again=won_again,
        lost_again=lost_again,
        declined=denied,
        restarted=started,
        free=int(won + lost > 0),
        ahead=int(cash > 0),
        equal=int(cash == 0),
        behind=int(cash < 0),
        ahead_free=int(raw > 0),
        equal_free=int(raw == 0),
        behind_free=int(raw < 0),
        prefix_free=int(low_raw < 0),
        prefix_d=int(low_d < 0),
        behind_d=int(vs_default < 0),
        floor=low_raw,
        floor_d=low_d,
    )


def panel(rows, model, previous):
    sums = {k: Counter() for k, _, _ in specification()}
    trace = {k: hashlib.sha256() for k in sums}
    worst = {k: [0, 0, 0] for k in sums}
    clean = Counter()
    for index, who, all_y, options, knn in records(rows, model):
        y = all_y[FIRST:]
        h = options[1][FIRST:]
        d = options[0][FIRST:]
        misses = faults(all_y, options)
        c = tuple(options[propose(misses[t - 4])][t] for t in range(FIRST, len(all_y)))
        variants = dict(rolling=c, default=d, knn48=knn[FIRST:], stop=c, late=c, front=h)
        for key, seq in {"local": h, "default": d, "knn48": knn[FIRST:], "rolling": c}.items():
            clean[key] += sum(a == b for a, b in zip(seq, y, strict=True))
        for name, mode, budget in specification():
            path = build(y, h, variants[mode], mode, budget)
            summary = totals(y, h, d, path)
            # One flipped first or second raw reply creates an extra tie-break
            # but never changes the certified bit or any later decision.
            if summary["active"]:
                for lie in (1, path[-1]):
                    twin = build(y, h, variants[mode], mode, budget, lie)
                    demand(twin[:2] == path[:2] and twin[2] == summary["worst"], "first/last tie")
            low = summary.pop("floor")
            other = summary.pop("floor_d")
            peak = worst[name]
            worst[name] = [min(low, peak[0]), min(other, peak[1]), max(summary["worst"], peak[2])]
            sums[name].update(summary)
            trace[name].update(bytes([index, who, len(y), *path[0], *path[1]]))
    demand(
        all(value == previous["policies"][key]["score"] for key, value in clean.items()),
        "parent policies",
    )
    return dict(
        scores=dict(clean),
        policies={
            key: dict(
                **row,
                floor=worst[key][0],
                floor_d=worst[key][1],
                peak=worst[key][2],
                trace=trace[key].hexdigest(),
            )
            for key, row in sums.items()
        },
    )


def score(folder):
    study = ROOT / "research"
    prior = study / "evidence/candidate-limit.json"
    demand(digest(prior) == PARENT and digest(study / "SEED_RECEIPT_PROTOCOL.md") == PLAN, "plan")
    previous = json.loads(prior.read_bytes())
    parent, data = inputs(folder)
    demand(previous["ledger"] == parent["inputs"]["ledger"], "source")
    results = {}
    for model in FAMILIES:
        results[model] = {}
        for label, group in data.items():
            r = panel(group, model, previous["cells"][model][label])
            results[model][label] = r
            print(label, model, r["scores"]["knn48"], r["policies"]["rolling-1"]["adjusted"], flush=True)
    return dict(
        schema="tfcd.seed-receipt.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=previous["ledger"],
        primary="rolling-1",
        cells=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder))
