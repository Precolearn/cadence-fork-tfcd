"""Limits of selecting between two already-issued native candidates on sealed traces."""

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

from fault_eval import demand

from tfcd.artifacts import digest, write

ROOT = Path(__file__).resolve().parents[1]
PLAN = "46d1e5a84b40ee3e3160286f0cb6c6d144219ddbf435ead58a095b81811badf0"
PARENT = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
BUDGETS = (0, 1, 2, 4, 8, 16)
FIELDS = ("net3", "net8", "last3", "detail3", "state")
CUTS = (160, 300, 420, 560)


def opportunities(path, labels, start=60):
    """Emit only contests. Common outcomes still consume positions in the history."""
    memory = deque(maxlen=8)
    for t, (a, h, y, local) in enumerate(
        zip(path["action"], path["local"], labels, path["safe"], strict=True)
    ):
        if local == "1":
            demand(a == h, "safety decision")
            memory.clear()
            continue
        if t >= start and a != h:
            demand(len(memory) == 8, "incomplete history")
            triplet = tuple(memory)[-3:]
            delta = tuple(x - z for x, z in triplet)
            changed = path["context"][t] != path["context"][t - 1]
            keys = (sum(delta), sum(x - z for x, z in memory), delta, triplet, (triplet, a, changed))
            yield t, keys, a == y
        memory.append((int(a == y), int(h == y)))


def switch_curve(wins, budgets=BUDGETS):
    """Best disagreement count by switch allowance. Both initial states are free."""
    a = [0] * (max(budgets) + 1)
    h = a.copy()
    for win in wins:
        for b in range(len(a) - 1, 0, -1):
            a[b] = max(a[b], h[b - 1]) + win
            h[b] = max(h[b], a[b - 1]) + (not win)
        a[0] += win
        h[0] += not win
    return [max(a[k], h[k]) for k in budgets]


def transfer_wins(pool, held_out, key):
    # pool and held_out are signed counts. Counter subtraction would discard negative values.
    return pool[key] - held_out[key] > 0


def make_pool(rows, arm):
    all_counts = Counter()
    by_id = defaultdict(Counter)
    for row in rows:
        if row["track"] != "real":
            continue
        own = by_id[row["index"]]
        for _, keys, win in opportunities(row["paths"][arm], row["truth"]):
            for item in zip(FIELDS, keys, strict=True):
                all_counts[item] += 1 if win else -1
                own[item] += 1 if win else -1
    return all_counts, by_id


def table_scores(both, pairs):
    return [both + sum(pair[(mask >> i) & 1] for i, pair in enumerate(pairs)) for mask in range(128)]


def cell(rows, arm, pool, train):
    wins = defaultdict(Counter)
    hits = Counter()
    counts = Counter()
    onset = Counter()
    curve = Counter()
    for row in rows:
        path = row["paths"][arm]
        truth = row["truth"]
        for ref in ("knn48", "knn64"):
            hits[ref] += sum(
                a == y for a, y in zip(row["paths"][ref]["action"][60:], truth[60:], strict=True)
            )
        walk = []
        for t in range(60, len(truth)):
            tag = ("neither", "H", "A", "both")[
                2 * (path["action"][t] == truth[t]) + (path["local"][t] == truth[t])
            ]
            counts[tag] += 1
            if row["world"] == "reversing" and any(begin <= t < begin + 20 for begin in CUTS):
                onset[tag] += 1
        held = train[row["index"]]
        for _, keys, win in opportunities(path, truth):
            walk.append(win)
            for item in zip(FIELDS, keys, strict=True):
                field, _ = item
                wins[field][item[1], int(win)] += 1
                hits[field] += transfer_wins(pool, held, item) == win
            hits["three"] += (keys[0] > 0) == win
            hits["eight"] += (keys[1] > 0) == win
        curve.update(dict(zip(BUDGETS, switch_curve(walk), strict=True)))
    both = counts["both"]
    pairs = [[wins["net3"][i, b] for b in (0, 1)] for i in range(-3, 4)]
    masks = table_scores(both, pairs)
    bound = {}
    for field in FIELDS:
        w = wins[field]
        bound[field] = both + sum(max(w[k, 0], w[k, 1]) for k in {k for k, _ in w})
    full = both + counts["A"] + counts["H"]
    demand(
        max(masks) == bound["net3"] <= bound["last3"] <= bound["detail3"] <= bound["state"] <= full,
        "refinement",
    )
    switches = [curve[b] + both for b in BUDGETS]
    demand(
        switches == sorted(switches) and switches[-1] <= full and sum(map(sum, pairs)) + both == full,
        "limits",
    )
    demand(
        sum(counts.values()) == 12400 and len(rows) == 20 and full == 12400 - counts["neither"],
        "coverage",
    )
    return dict(
        joint=[counts[k] for k in ("neither", "H", "A", "both")],
        onset=[onset[k] for k in ("neither", "H", "A", "both")],
        solo=dict(A=both + counts["A"], H=both + counts["H"], knn48=hits["knn48"], knn64=hits["knn64"]),
        fixed=dict(three=both + hits["three"], eight=both + hits["eight"]),
        transfer={field: both + hits[field] for field in FIELDS},
        upper=bound,
        oracle=full,
        switches=switches,
        net3=pairs,
        thresholds=[masks[(128 - (1 << i))] for i in range(8)],
    )


def verdict(cells):
    key_cells = [v for k, v in cells.items() if k.split("/")[0] in ("real", "repeat")]
    demand(len(key_cells) == 4, "HAR grid")

    def compare(ref):
        accepted = set(range(128))
        verdicts = Counter()
        for v in key_cells:
            target = v["solo"][ref]
            scores = table_scores(v["joint"][3], v["net3"])
            accepted.intersection_update(i for i, hits in enumerate(scores) if hits >= target)
            for name, hits in {**v["fixed"], **v["transfer"]}.items():
                verdicts[name] += hits >= max(target, v["solo"]["H"])
            verdicts["four"] += v["switches"][BUDGETS.index(4)] >= target
        return dict(tables=len(accepted), cells=dict(verdicts))

    return {ref: compare(ref) for ref in ("knn48", "knn64")}


def evaluate(ledger):
    plan = ROOT / "research/NATIVE_CHOICE_PROTOCOL.md"
    parent = ROOT / "research/evidence/capacity.json"
    demand(digest(plan) == PLAN and digest(parent) == PARENT, "preregistration or parent")
    original = json.loads(parent.read_bytes())
    demand(digest(ledger) == original["ledger"], "unverified native actions")
    rows = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["track"] + "/" + row["world"]].append(row)
        demand(row["paths"]["native"]["local"] == row["paths"]["dual64"]["local"], "fallback changed")
    demand(set(grouped) == set(original["cells"]) and len(rows) == 140, "tasks")
    arms = {}
    for arm in ("native", "dual64"):
        pool, train = make_pool(rows, arm)
        cells = {k: cell(group, arm, pool, train) for k, group in grouped.items()}
        arms[arm] = dict(groups=cells, verdict=verdict(cells))
    return dict(
        schema="tfcd.native-choice.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=original["ledger"],
        streams=len(rows),
        ticks=len(rows) * 680,
        scored=len(rows) * 620,
        joint_order=["neither", "H", "A", "both"],
        net3_order=["H", "A"],
        budgets=list(BUDGETS),
        arms=arms,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "output already exists")
    report = evaluate(args.ledger)
    write(args.output, report)
    print("Scored", report["streams"], "native pairs", report["scored"], "decisions per arm")
