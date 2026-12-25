"""Score the fixed admission rule before the paid decision, preserving actual participant counts."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from borrow_credit_scores import simulate
from fault_eval import demand
from qualified_check_eval import BASELINE, PLAN, ROOT, SHA, SOURCE, TRIALS
from query_cost_eval import partition
from settled_credit_scores import ARMS, IDENTIFIERS, evaluate, read_part, trace_payoff

from tfcd.artifacts import digest, write

METHODS = ("started", "first", "am", "open", "narrow", "same_first", "withdraw")


def members(signals, rule):
    demand(rule in METHODS, "method")
    started = False
    for key in signals:
        core = key in (3, 9, 11)
        if rule in ("am", "first"):
            take = key in IDENTIFIERS
        else:
            active = rule == "open" or (started and rule != "narrow")
            take = core or (active and key == 10)
        yield take
        started = started or core


def decide(sequence, method, error=0):
    strategy = {"am": "am", "first": "first", "same_first": "first"}.get(method, "any")
    bill, chosen = simulate(sequence, strategy, error)
    if method == "withdraw":
        chosen = [(taken if charge else 0, charge) for taken, charge in chosen]
    return bill, chosen


def routes(rows, parts, kind, size):
    cases = []
    participants = [0] * size
    cells = [0] * 32
    points = 0
    sequences = set()
    for identity, bucket in groupby(range(len(rows)), key=lambda j: bytes(rows[j, 1:6])):
        demand(identity not in sequences, "split history")
        sequences.add(identity)
        ids = list(bucket)
        times = [int(rows[i, 7]) * 256 + int(rows[i, 8]) for i in ids]
        demand(times == sorted(set(times)) and times[0] >= 60 and times[-1] < 680, "chronology")
        keys = [int(parts["key"][i]) for i in ids]
        changes = []
        voted = []
        back = int(parts["world"][ids[0]]) == 3
        for i, signal, keep in zip(ids, keys, members(keys, kind), strict=True):
            if not keep:
                continue
            group = int(parts["group"][i])
            margin = int(parts["delta"][i])
            entries = [(5 * group + int(parts["world"][i]), margin)]
            if back:
                person = int(parts["p"][i]) - 1
                participants[person] += 1
                cells[group] += 1
                points += int(margin > 0)
                entries.extend(((160 + person, margin), (190, margin), (191, int(parts["extra"][i]))))
                if parts["aligned"][i]:
                    entries.append((5 * group + 4, margin))
            voted.append(signal)
            changes.append((margin > 0, entries))
        if changes:
            cases.append((changes, back, tuple(voted)))
    return cases, dict(people=participants, cells=cells, positive=points)


def recipients(cases, method, size):
    wins = np.zeros(size, dtype=int)
    single = wins.copy()
    stream = wins.copy()
    for changes, back, signals in cases:
        if not back:
            continue
        inputs = tuple(zip(signals, (v for v, _ in changes), strict=True))
        count, options = decide(inputs, method)
        _, nominal = trace_payoff(changes, options)
        floor = nominal.copy()
        for err in range(1, count + 1):
            _, choices = decide(inputs, method, err)
            _, alternative = trace_payoff(changes, choices)
            for slot in nominal.keys() | alternative.keys():
                if 160 <= slot < 160 + size:
                    floor[slot] = min(floor[slot], alternative[slot])
        for col in floor:
            if 160 <= col < 160 + size:
                idx = col - 160
                wins[idx] += nominal[col]
                single[idx] = max(single[idx], nominal[col] - floor[col])
                stream[idx] += floor[col]
    return dict(clean=wins.tolist(), single=(wins - single).tolist(), stream=stream.tolist())


def report(rows, size):
    demand(size in (21, 30) and len(rows) and int(rows[:, 9].max()) <= size, "recipient set")
    _, _, target, signals = partition(rows)
    models = {}
    for mode in METHODS:
        histories, support = routes(rows, signals, mode, size)
        spec = dict(
            events=len(rows), target=list(map(int, target)), unit=signals["unit"], cases=histories
        )
        stats = evaluate(spec, mode, simulate=decide)
        people = recipients(histories, mode, size)
        for label, values in people.items():
            row = stats["risk"][label]
            padded = values + [0] * (30 - size)
            demand(
                row["protected"] == sum(v >= 0 for v in padded) and row["minimum"] == min(padded),
                "fixed-width result",
            )
            row.update(minimum=min(values), protected=sum(v >= 0 for v in values))
        models[mode] = dict(**stats, coverage=support, individual=people)
    chosen = models["started"]
    t = chosen["risk"]["single"]
    ref = models["first"]["risk"]["single"]["votes"]
    direct = chosen["return_direct"]
    cover = chosen["coverage"]
    demand(
        chosen["risk"]["clean"]["gain"] - models["withdraw"]["risk"]["clean"]["gain"]
        == direct[0] - direct[1],
        "direct choices",
    )
    demand(
        chosen["coverage"] == models["same_first"]["coverage"] == models["withdraw"]["coverage"],
        "paired admissions",
    )
    ok = (
        t["passed"]
        and min(cover["people"] + cover["cells"]) > 0
        and 10 * t["votes"] <= 9 * ref
        and direct[0] > direct[1]
        and chosen["violating_paths"] == 0
    )
    return dict(
        events=len(rows),
        required=int(target[190]),
        size=size,
        methods=models,
        saved=ref - t["votes"],
        passed=ok,
    )


def score(folder):
    selection = dict(protocol=PLAN, prior=BASELINE, har=SOURCE, wisdm=SHA)
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        digest(ROOT / "research/QUALIFIED_CHECK_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/borrow-credit.json") == BASELINE,
        "references",
    )
    demand(
        trace["selection"] == json.loads((folder / "selection.json").read_bytes()) == selection
        and trace["trials"].keys() == TRIALS.keys(),
        "reserved cohorts",
    )
    trials = {}
    for name, (_, first, origin, size) in TRIALS.items():
        meta = trace["trials"][name]
        demand(
            meta["draws"] == [first, first + 23]
            and meta["population"] == size
            and meta["origin"] == origin
            and meta["streams"] == 15360
            and meta["ticks"] == 10444800,
            "trial specification",
        )
        rows = read_part(folder / (name + ".bin.gz"), meta)
        ids = rows[:, 2].astype(int) + origin
        demand(np.all((first <= ids) & (ids < first + 24)) and np.all(rows[:, 0] < 2), "draw numbers")
        trials[name] = {}
        for i, arm in enumerate(ARMS):
            result = report(rows[rows[:, 0] == i], size)
            trials[name][arm] = result
            print(name, arm, result["saved"], result["passed"], flush=True)
    return dict(
        schema="tfcd.qualified-check.v1",
        protocol=PLAN,
        trace=trace,
        trials=trials,
        passed=all(v["passed"] for case in trials.values() for v in case.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "qualified-check.json", score(args.folder))
