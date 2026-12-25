"""Measure the least number of perfect, immediate answers on fixed CH opportunities."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np
from borrow_table_eval import ARMS, EVIDENCE, ROOT, collect, enumerate_tables, extract, prior
from fault_eval import demand

from tfcd.artifacts import digest, write

LOCK = "a2191d179d622c25e2b456134f4682bc3c20512ef552f4385ba74b77d094f3ba"
BASE = "a8e901cc677d929a35d00b6c078176d2c3d1bb9370495a289d63c359de32b086"
GROUPS = ("fit", "repeat", "previous", "test")
FORMS = {"direct": (0, 1), "query": (1, 2), "flex": (0, 1, 2)}
RECORD = EVIDENCE / "borrow-table.json"


def half(contrib, price, allowed, start, stop):
    """Expand one side only, retaining the full ternary contribution to each code."""
    value = np.zeros((1, contrib.shape[2]), dtype=contrib.dtype)
    paid = np.zeros(1, dtype=int)
    tag = np.zeros(1, dtype=int)
    for j in range(start, stop):
        value = np.vstack([value + contrib[j, a] for a in allowed])
        paid = np.concatenate([paid + (price[j] if a == 2 else 0) for a in allowed])
        tag = np.concatenate([tag + 3**j * a for a in allowed])
    return value, paid, tag


def compatible(contrib, price, target, allowed):
    """Intersect sets of acceptable upper halves. Low bit means cheapest, then smallest ID."""
    n = len(price)
    left, fees, ids = half(contrib, price, allowed, 0, n // 2)
    right, high, codes = half(contrib, price, allowed, n // 2, n)
    order = np.lexsort((codes, high))
    right = right[order]
    masks = [(1 << len(order)) - 1] * len(left)
    constraints = []
    for c, b in enumerate(target):
        needed = b - left[:, c]
        if min(right[:, c]) >= max(needed):
            continue
        constraints.append((np.count_nonzero(needed > max(right[:, c])), c))
    for _, c in sorted(constraints, reverse=True):
        bins = {}
        for q, v in enumerate(right[:, c]):
            bins[v] = bins.get(v, 0) | (1 << q)
        keys = sorted(bins)
        current = 0
        lookup = {}
        for need in sorted(set(target[c] - left[:, c]), reverse=True):
            while keys and keys[-1] >= need:
                current |= bins[keys.pop()]
            lookup[need] = current
        masks = [
            bits & lookup[x] if bits else 0 for bits, x in zip(masks, target[c] - left[:, c], strict=True)
        ]
        if not any(masks):
            break
    return fees, ids, high, codes, order, masks


def solve(contrib, price, target, allowed):
    fees, ids, high, codes, order, masks = compatible(contrib, price, target, allowed)
    legal = 0
    best = None
    for i, mask in enumerate(masks):
        if mask:
            legal += mask.bit_count()
            r = order[(mask & -mask).bit_length() - 1]
            pair = int(fees[i] + high[r]), int(ids[i] + codes[r])
            if best is None or pair < best:
                best = pair
    return dict(count=legal, best=list(best) if best else None)


def partition(raw):
    """Return a common set of additive inequalities, with exact matched-amount weights."""
    rows = raw.astype(int)
    _, side, rep, _, init, world, area, _, _, p, y, a, h, c, m, k, _, _, direction = rows.T
    key = (a == c).astype(int) + 2 * (m == c) + 4 * (k == c) + 8 * (direction > 8)
    group = 16 * side + 8 * init + ((rep - 9) // 3) % 8
    delta = np.where(y == c, 1, -1)
    idx = np.arange(len(raw))
    exposure = world == 3
    aligned = exposure & (area == 1)
    demand(
        np.all(h != c) and np.all((y == h) | (y == c)) and np.all((p >= 1) & (p <= 30)), "binary outcome"
    )
    demand(np.all(p % 2 != side) and np.all((world < 4) & (area < 3)), "owner and world")
    layer = (group * 31 + p) * 3 + area
    size = np.bincount(layer[exposure])
    balance = np.zeros(len(size), dtype=int)
    np.add.at(balance, layer[exposure], delta[exposure])
    unit = lcm(*(int(n) for n in set(size) if n > 0))
    exact = object if unit * (len(rows) + 1) * 8 >= 2**62 else np.int64
    extra = np.zeros(len(rows), dtype=exact)
    for j in idx[exposure]:
        level = layer[j]
        extra[j] = (unit // int(size[level])) * (int(size[level]) * int(delta[j]) - int(balance[level]))
    demand(sum(map(int, extra)) == 0, "all-C surplus")
    matrix = np.zeros((16, 3, 192), dtype=exact)
    counts = np.bincount(key, minlength=16)
    for action in (1, 2):
        active = idx if action == 1 else idx[delta > 0]

        def add(ix, col, values, action=action):
            np.add.at(matrix[:, action, :], (key[ix], col), values)

        add(active, 5 * group[active] + world[active], delta[active])
        x = active[aligned[active]]
        add(x, 5 * group[x] + 4, delta[x])
        x = active[exposure[active]]
        add(x, 159 + p[x], delta[x])
        add(x, 190, delta[x])
        add(x, 191, extra[x])
    goal = np.zeros(192, dtype=exact)
    goal[4:160:5] = 1
    goal[190] = int(delta[exposure].sum())
    goal[191] = 1
    demand(np.all(matrix[:, 2] >= matrix[:, 1]) and np.all(matrix[:, 2] >= 0), "unreachable maximum")
    return (
        matrix,
        counts,
        goal,
        dict(
            unit=unit, key=key, p=p, group=group, delta=delta, world=world, aligned=aligned, extra=extra
        ),
    )


def breakdown(parts, code):
    matrix, _, target, ix = parts
    tags = np.array([code // 3**i % 3 for i in range(16)])
    values = matrix[np.arange(16), tags].sum(0)
    cells = values[:160].reshape(32, 5)
    people = values[160:190]
    margin = Fraction(int(values[-1]), ix["unit"])
    here = tags[ix["key"]]
    ask = here == 2
    take = (here == 1) | (ask & (ix["delta"] > 0))
    back = ix["world"] == 3
    ok = bool(np.all(values >= target))
    risk = None
    if ok:
        fragile = values[5 * ix["group"] + ix["world"]] == 0
        fragile |= ix["aligned"] & (values[ix["group"] * 5 + 4] == 1)
        fragile |= back & (
            (values[-2] == target[-2])
            | (values[159 + ix["p"]] == 0)
            | (values[-1] <= np.abs(ix["extra"]))
        )
        risk = int(np.sum(fragile & ask))
    demand(int((ix["delta"] * take * back).sum()) == int(people.sum()) == int(values[-2]), "return gain")
    return dict(
        code=int(code),
        fees=int(ask.sum()),
        return_fees=int((ask & back).sum()),
        adopted=int((take & back).sum()),
        gain=int(values[190]),
        above=[margin.numerator, margin.denominator],
        cells=int(np.sum((cells[:, :4].min(1) >= 0) & (cells[:, 4] > 0))),
        protected=int((people >= 0).sum()),
        by_cell=cells.tolist(),
        people=people.tolist(),
        passed=ok,
        fragile=risk,
    )


def hindsight(parts):
    table, _, _, ix = parts
    full = table[:, 1].sum(0)
    groups = full[:160].reshape(32, 5)
    if min(groups[:, 3]) < 0 or min(groups[:, 4]) <= 0:
        return None
    bills = [sum(max(0, -int(v)) for v in groups[:, j]) for j in range(3)]
    unpaid = {k: max(0, -int(v)) for k, v in enumerate(full[160:190], 1)}
    helped = set(ix["p"][ix["extra"] < 0])
    if not helped:
        return None
    premium = int(not any(unpaid[k] > 0 for k in helped))
    bills.append(sum(unpaid.values()))
    return dict(by_world=bills, additional=premium, fees=sum(bills) + premium)


def plan(rows):
    parts = partition(rows)
    return {label: solve(*parts[:3], actions) for label, actions in FORMS.items()}


def selection(data):
    chosen = {}
    for i, name in enumerate(ARMS):
        fit = data[(data[:, 0] == i) & (data[:, 2] < 33)]
        chosen[name] = plan(fit)
    return dict(protocol=LOCK, prior=BASE, chosen=chosen)


def summary(rows, frozen):
    parts = partition(rows)
    views = {}
    for label, actions in FORMS.items():
        found = solve(*parts[:3], actions)
        best = found["best"]
        chosen = frozen[label]["best"]
        top = breakdown(parts, best[1]) if best else None
        fixed = breakdown(parts, chosen[1]) if chosen else None
        if best:
            demand(top["passed"] and top["fees"] == best[0], "minimum cost")
        views[label] = dict(count=found["count"], optimal=top, selected=fixed)
    primary = views["flex"]["selected"]
    passed = bool(primary and primary["passed"] and primary["fees"] < len(rows))
    baseline = breakdown(parts, (3**16 - 1) // 2)
    return dict(
        events=len(rows),
        opportunities=parts[1].tolist(),
        by_world=np.bincount(rows[:, 5], minlength=4).tolist(),
        minimum=hindsight(parts),
        controls=views,
        passed=passed,
        baseline=baseline,
    )


def previous(old, mid):
    demand(
        digest(RECORD) == BASE and digest(ROOT / "research/QUERY_COST_PROTOCOL.md") == LOCK,
        "frozen input",
    )
    base = json.loads(RECORD.read_bytes())
    first, rows = prior(old)
    demand(first["har"] == base["har"], "HAR parent")
    with gzip.open(mid, "rb") as f:
        raw = f.read(19 * base["events"] + 1)
    demand(
        len(raw) == 19 * base["events"] and hashlib.sha256(raw).hexdigest() == base["disputes"],
        "previous permutations",
    )
    return base, np.vstack((rows, np.frombuffer(raw, "u1").reshape(-1, 19)))


def analyze(data, lock, base):
    layouts = {}
    for i, name in enumerate(ARMS):
        views = {}
        for j, title in enumerate(GROUPS):
            rows = data[(data[:, 0] == i) & ((data[:, 2] - 9) // 24 == j)]
            view = summary(rows, lock["chosen"][name])
            if j < 3:
                orig = base["layouts"][name]["stages"][("fit", "repeat", "new")[j]]
                demand(enumerate_tables(collect(rows))[3] == orig["trace"], "previous scores")
                demand(orig["all"]["counts"][-1] == view["controls"]["direct"]["count"], "old tables")
                for field in ("by_cell", "people"):
                    demand(view["baseline"][field] == orig["controls"]["CH"][field], "CH totals")
            if j == 0:
                for kind, stats in view["controls"].items():
                    chosen = lock["chosen"][name][kind]
                    demand(
                        stats["selected"] == stats["optimal"] and stats["count"] == chosen["count"],
                        "selection",
                    )
            print(name, title, view["events"], view["passed"], flush=True)
            views[title] = view
        layouts[name] = views
    return layouts


def compute(old, mid, har, out):
    base, earlier = previous(old, mid)
    demand(digest(har) == base["har"], "data mismatch")
    out.mkdir(parents=True, exist_ok=False)
    lock = selection(earlier)
    write(out / "selection.json", lock)
    print("Locked", lock["chosen"], flush=True)
    raw, trace = extract(har, out, range(81, 105))
    with (
        (out / "opportunities.bin.gz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as dest,
    ):
        dest.write(raw)
    fresh = np.frombuffer(raw, "u1").reshape(-1, 19)
    demand(np.all((fresh[:, 2] >= 81) & (fresh[:, 2] <= 104)), "new permutations")
    layouts = analyze(np.vstack((earlier, fresh)), lock, base)
    write(
        out / "query-cost.json",
        dict(
            schema="tfcd.query-cost.v1",
            protocol=LOCK,
            prior=BASE,
            har=base["har"],
            events=len(fresh),
            streams=15360,
            ticks=10444800,
            trace=trace,
            selection=lock,
            disputes=hashlib.sha256(raw).hexdigest(),
            layouts=layouts,
            passed=all(v["test"]["passed"] for v in layouts.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("mid", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    compute(args.old, args.mid, args.har, args.out)
