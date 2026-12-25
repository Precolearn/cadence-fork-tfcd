"""Count single interventions separately from continuously recomputed decisions."""

import argparse
import gzip
import json
from pathlib import Path

from context_lock_build import ROOT
from expiry_eval import CAPACITY, DESIGN, MODES
from fault_eval import demand
from learning_eval import recovery

from tfcd.artifacts import digest, write

FIELDS = (
    "sites",
    "now",
    "later",
    "next_context",
    "later_action",
    "won",
    "lost",
    "win_then_loss",
    "loss_then_win",
)


def forks(result, y, source):
    _, a, h, actions, _ = result["routes"]["timely"]
    outcomes = {name: [0] * len(FIELDS) for name in ("agree", "behind", "tie", "ahead")}
    example = None
    lead = [int(i == k) - int(j == k) for i, j, k in zip(h, a, y, strict=True)]
    for t, (bits, contexts) in zip(range(60, 638), result["pairs"], strict=True):
        demand(0 <= bits < 2**43 and 0 <= contexts < 2**43 and not contexts & 1, "mask")
        late = f"{bits:043b}"[::-1]
        demand(late[0] == h[t], "missing fallback")
        support = sum(lead[t - 8 : t])
        group = (
            "agree" if a[t] == h[t] else ("ahead" if support > 0 else "behind" if support < 0 else "tie")
        )
        effects = [
            int(u == z) - int(v == z)
            for u, v, z in zip(late, actions[t : t + 43], y[t : t + 43], strict=True)
        ]
        net = sum(effects)
        now = effects[0]
        changed = late[1:] != actions[t + 1 : t + 43]
        if group == "agree" and changed and example is None:
            example = [
                source,
                t,
                1 + next(i for i, x in enumerate(effects[1:]) if x),
                int(bool(contexts & 2)),
                net,
            ]
        values = (
            1,
            now,
            net - now,
            bool(contexts & 2),
            changed,
            net > 0,
            net < 0,
            now > 0 > net,
            now < 0 < net,
        )
        for j, v in enumerate(values):
            outcomes[group][j] += v
    return outcomes, example


def route_record(bits, truth, founder):
    _, a, h, issued, flags = bits
    hits = [p == q for p, q in zip(issued, truth, strict=True)]
    changes = []
    if founder:
        for start, stop in ((160, 300), (300, 420), (420, 560), (560, 680)):
            changes.append(recovery(hits[start:stop]))
    same = sum(u == v and s == "1" for u, v, s in zip(a[60:], h[60:], flags[60:], strict=True))
    return sum(hits[60:]), flags[60:].count("1"), same, changes


def summarize(records, founder):
    out = {}
    example = None
    effects = {}
    wins = {k: [] for k in (*MODES, "knn48")}
    for i, (test, source) in enumerate(records):
        y = source["truth"]
        buckets, first = forks(test, y, i)
        if example is None:
            example = first
        for key, values in buckets.items():
            agg = effects.setdefault(key, [0] * len(FIELDS))
            for j, value in enumerate(values):
                agg[j] += value
        for key in MODES:
            wins[key].append(route_record(test["routes"][key], y, founder))
        ref = source["paths"]["knn48"]["action"]
        wins["knn48"].append(route_record([None, ref, ref, ref, "0" * 680], y, founder))
    for key, values in wins.items():
        hit, late, same, rates = zip(*values, strict=True)
        entry = dict(
            hits=sum(hit),
            late=sum(late),
            late_agree=sum(same),
            delta=[u - v[0] for u, v in zip(hit, wins["timely"], strict=True)],
        )
        if founder:
            times = [v for group in rates for v in group]
            entry["times"] = times
            entry["met"] = sum(t is not None and t <= 42 for t in times)
        out[key] = entry
    main = out["lead_diff"]
    ok = (
        main["met"] == 80
        if founder
        else (
            main["hits"] > max(out["timely"]["hits"], out["late"]["hits"])
            and main["hits"] >= out["knn48"]["hits"]
        )
    )
    return dict(slots=effects, routes=out, example=example, passed=ok)


def report(capacity, ledger):
    demand(digest(ROOT / "research/EXPIRY_PROTOCOL.md") == DESIGN, "protocol")
    demand(digest(capacity) == json.loads(CAPACITY.read_bytes())["ledger"], "parent")
    groups = {}
    with gzip.open(ledger, "rt", encoding="ascii") as src, capacity.open() as old:
        for line in old:
            row = json.loads(line)
            if row["track"] == "margin":
                continue
            for layout in ("native", "dual64"):
                label = [layout, row["track"], row["world"]]
                records = groups.setdefault("/".join(label), [])
                item = json.loads(src.readline())
                demand(item["source"] == [*label, len(records)] and row["index"] == len(records), "order")
                records.append((item, row))
        demand(
            src.read(1) == "" and len(groups) == 10 and all(len(v) == 20 for v in groups.values()), "rows"
        )
    cells = {key: summarize(rows, "founders" in key) for key, rows in groups.items()}
    passed = {
        k: all(v["passed"] for key, v in cells.items() if key.startswith(k + "/"))
        for k in ("native", "dual64")
    }
    return dict(
        protocol=DESIGN,
        capacity=digest(capacity),
        ledger=digest(ledger),
        fields=FIELDS,
        cells=cells,
        passed=passed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("capacity", "ledger", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    result = report(args.capacity, args.ledger)
    demand(not args.output.exists(), "existing output")
    write(args.output, result)
    print(result["passed"])
