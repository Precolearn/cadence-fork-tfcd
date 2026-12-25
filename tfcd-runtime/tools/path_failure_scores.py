"""Calculate exact fault counts for each promise on the six fixed admission ledgers."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from fault_eval import demand
from qualified_check_scores import ARMS, ROOT, decide, partition, read_part, routes, trace_payoff

from tfcd.artifacts import digest, write

PLAN = "6d8260e151650fa0bd4cb7e12957769afe30a107f9694044790e15f9f22b93b7"
SOURCE = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"
LIMIT = 7680


def threshold(value, losses, goal, unit=1):
    """Smallest number of distinct failures reaching a strictly sub-target score."""
    demand(value >= goal and len(losses) <= LIMIT and all(x >= 0 for x in losses), "invalid profile")
    for i, loss in enumerate(sorted(losses, reverse=True), 1):
        if value - loss < goal:
            return [i, str(Fraction(value, unit)), str(Fraction(value - loss, unit))]
        value -= loss
    return None


def trial(changes, signals, at):
    seq = tuple(zip(signals, [right for right, _ in changes], strict=True))
    cost, decisions = decide(seq, "started", at)
    lower, payoff = trace_payoff(changes, decisions)
    demand(lower >= 0 and cost == sum(x[1] for x in decisions), "unprotected history")
    payoff[192] = -cost
    return payoff


def report(rows, reference):
    size = reference["size"]
    old = reference["methods"]["started"]
    _, _, target, parts = partition(rows)
    paths, cover = routes(rows, parts, "started", size)
    cap = len(rows)
    save = 9 * reference["methods"]["first"]["risk"]["single"]["votes"] // 10
    demand(
        reference["passed"]
        and cover == old["coverage"]
        and reference["events"] == cap
        and reference["required"] == target[190],
        "source results",
    )
    origin = Counter()
    drops = defaultdict(list)
    synced = defaultdict(Counter)
    touched = Counter()
    for changes, _, signals in paths:
        normal = trial(changes, signals, 0)
        origin.update(normal)
        worst = Counter()
        for j in range(1, 1 - normal[192]):
            use = trial(changes, signals, j)
            touched[j] += 1
            for col in normal.keys() | use.keys():
                loss = normal[col] - use[col]
                worst[col] = max(worst[col], loss)
                synced[j][col] -= loss
        for col, x in worst.items():
            if x > 0:
                drops[col].append(x)
    ids = range(160, 160 + size)
    # Check all coordinates reported by the prior study at its three endpoints.
    for scenario, f in (("clean", lambda v: 0), ("single", lambda v: max(v, default=0)), ("stream", sum)):
        vec = [origin[col] - f(drops[col]) for col in range(193)]
        known = old["risk"][scenario]
        demand([vec[i] for i in ids] == old["individual"][scenario], "person endpoints")
        demand(
            vec[190] == known["gain"]
            and -vec[192] == known["votes"]
            and Fraction(vec[191], parts["unit"]) == Fraction(*known["above"]),
            "endpoints",
        )
        demand(
            all(vec[j] >= target[j] for j in range(160)) and known["cells"] == 32,
            "all original cell floors",
        )
    demand(len(paths) <= LIMIT and sum(touched.values()) == -origin[192], "reachable failures")

    def entry(j):
        return threshold(origin[j], drops[j], int(target[j]), int(parts["unit"]) if j == 191 else 1)

    def excess(v):
        bad = threshold(origin[192], drops[192], -v)
        return [bad[0], str(-int(bad[1])), str(-int(bad[2]))] if bad else None

    people = [entry(j) for j in ids]
    bounds = dict(
        people=min((x[0] for x in people if x), default=None),
        cells=None,
        gain=entry(190),
        random=entry(191),
        votes=excess(cap),
        saving=excess(save),
    )
    failures = [x[0] for x in (bounds["gain"], bounds["random"], bounds["votes"]) if x]
    if bounds["people"] is not None:
        failures.append(bounds["people"])
    basic = min(failures, default=LIMIT + 1) - 1
    safe = min(basic, bounds["saving"][0] - 1) if bounds["saving"] else basic
    together = []
    for j in sorted(touched):
        row = origin.copy()
        row.update(synced[j])
        losses = [row[i] for i in ids]
        cells = sum(all(row[i] >= target[i] for i in range(g, g + 5)) for g in range(0, 160, 5))
        valid = (
            cells == 32
            and min(losses) >= 0
            and row[190] >= target[190]
            and row[191] > 0
            and -row[192] <= cap
        )
        together.append(
            [
                j,
                touched[j],
                -row[192],
                row[190],
                min(losses),
                sum(v < 0 for v in losses),
                cells,
                int(valid),
                int(valid and -row[192] <= save),
            ]
        )
    return dict(
        paths=len(paths),
        clean=-origin[192],
        goal=int(target[190]),
        limit=cap,
        save_limit=save,
        first_failure=bounds,
        personal=people,
        base_safe=basic,
        safe=safe,
        shared=together,
    )


def score(folder):
    path = ROOT / "research/evidence/qualified-check.json"
    demand(digest(ROOT / "research/PATH_FAILURE_PROTOCOL.md") == PLAN and digest(path) == SOURCE, "plan")
    source = json.loads(path.read_bytes())
    demand(
        json.loads((folder / "trace.json").read_bytes()) == source["trace"]
        and digest(folder / "qualified-check.json") == SOURCE,
        "archive",
    )
    trials = {}
    for name, old in source["trials"].items():
        data = read_part(folder / (name + ".bin.gz"), source["trace"]["trials"][name])
        trials[name] = {}
        for i, arm in enumerate(ARMS):
            out = report(data[data[:, 0] == i], old[arm])
            trials[name][arm] = out
            print(name, arm, out["safe"], out["base_safe"], flush=True)
    return dict(schema="tfcd.path-failure.v1", protocol=PLAN, source=SOURCE, trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "existing result")
    write(args.output, score(args.folder))
