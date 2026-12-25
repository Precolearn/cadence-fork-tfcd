"""Rebuild the charged answers, count whole ternary subtrees and recount changed decisions."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

from check_borrow_table import counts, evaluate, history
from check_recipient import reconstruct
from check_validity import ROOT, require, sha

PROTOCOL = "a2191d179d622c25e2b456134f4682bc3c20512ef552f4385ba74b77d094f3ba"
PREVIOUS = "a8e901cc677d929a35d00b6c078176d2c3d1bb9370495a289d63c359de32b086"
FAMILIES = (("query", (1, 2)), ("direct", (0, 1)), ("flex", (0, 1, 2)))


def tree(amounts, restrictions, needs, alphabet):
    """Exact suffix bounds. Each surviving subtree contributes all assignments, including ties."""
    keys = sorted(range(len(amounts)), key=lambda j: (-amounts[j], j))
    width = len(keys)
    size = len(needs)
    lows = [[0] * size for _ in range(width + 1)]
    highs = [[0] * size for _ in range(width + 1)]
    for t in reversed(range(width)):
        slot = keys[t]
        for i, rule in enumerate(restrictions):
            weights = [rule[slot][a] for a in alphabet]
            lows[t][i] = lows[t + 1][i] + min(weights)
            highs[t][i] = highs[t + 1][i] + max(weights)
    free = min(alphabet)
    suffix = [sum(free * 3**j for j in keys[t:]) for t in range(width + 1)]

    @lru_cache(maxsize=1024)
    def visit(t, still):
        live = []
        for i, want in still:
            if want > highs[t][i]:
                return (0, None)
            if want > lows[t][i]:
                live.append((i, want))
        if not live:
            return (len(alphabet) ** (width - t), (0, suffix[t]))
        key = keys[t]
        number = 0
        low = None
        for letter in alphabet:
            outstanding = tuple((i, r - restrictions[i][key][letter]) for i, r in live)
            ways, pair = visit(t + 1, outstanding)
            number += ways
            if ways:
                cand = (pair[0] + (amounts[key] if letter == 2 else 0), pair[1] + letter * 3**key)
                if low is None or cand < low:
                    low = cand
        return (number, low)

    total, cheapest = visit(0, tuple(enumerate(needs)))
    visit.cache_clear()
    return dict(count=total, best=list(cheapest) if cheapest else None)


def prepare(rows, *, draws=range(9, 105)):
    bins = defaultdict(list)
    result = []
    for item in rows:
        _, side, rep, model, r, kind, phase, hi, lo, person, actual, a, h, c, m, k, seen, own, signed = (
            item
        )
        require(0 < person <= 30 and side == 1 - person % 2 and 60 <= 256 * hi + lo < 680, "receiver")
        require(r in [0, 1] and rep in draws and model < 20 and kind < 4 and phase < 3, "sample")
        require(
            max(own, signed) <= 16 and seen <= 8 and set([actual, a, h, c, m, k]) == {0, 1} and h != c,
            "votes",
        )
        group = ((2 * side + r) * 8) + ((rep - 9) % 24) // 3
        key = int(f"{int(signed > 8)}{int(k != h)}{int(m != h)}{int(a != h)}", 2)
        person -= 1
        advantage = 1 if h != actual else -1
        layer = (group, person, phase) if kind == 3 else None
        if layer is not None:
            bins[layer].append(advantage)
        result.append((key, group, kind, phase, person, advantage, layer))
    mean = {ix: Fraction(sum(v), len(v)) for ix, v in bins.items()}
    return [
        (j, g, w, b, p, d, d - mean[t] if t is not None else Fraction()) for j, g, w, b, p, d, t in result
    ]


def inequalities(events):
    unit = lcm(*(v.denominator for *_, v in events))
    constraints = [[[0, 0, 0] for _ in range(16)] for _ in range(192)]
    # Put the four worlds first, then all aligned windows, then each person.
    goal = [0] * 128 + [1] * 32 + [0] * 31 + [1]
    fees = [0] * 16
    for j, g, w, b, p, d, edge in events:
        fees[j] += 1
        changes = [(32 * w + g, d)]
        if w == 3:
            if b == 1:
                changes.append((128 + g, d))
            goal[190] += d
            changes.extend([(160 + p, d), (190, d), (191, int(edge * unit))])
        for i, v in changes:
            constraints[i][j][1] += v
            if d == 1:
                constraints[i][j][2] += v
    return fees, constraints, goal


def recount(events, code):
    original = code
    action = []
    for _ in range(16):
        code, letter = divmod(code, 3)
        action.append(letter)
    require(code == 0, "invalid action")
    groups = [[0] * 5 for _ in range(32)]
    by_person = [0] * 30
    used = 0
    value = Fraction()
    paid = []
    baseline = 0
    for key, g, w, b, p, d, s in events:
        choice = action[key]
        if choice == 2:
            paid.append((g, w, b, p, abs(s)))
        if w == 3:
            baseline += d
        if choice == 0 or (choice == 2 and d < 0):
            continue
        groups[g][w] += d
        if w == 3:
            used += 1
            by_person[p] += d
            value += s
            if b == 1:
                groups[g][4] += d
    cells = sum(min(u[:4]) >= 0 and u[4] > 0 for u in groups)
    kept = sum(v >= 0 for v in by_person)
    wins = sum(by_person)
    passed = cells == 32 and kept == 30 and wins >= baseline and value > 0
    damage = None
    if passed:
        damage = 0
        for g, w, b, p, drop in paid:
            if groups[g][w] - 1 < 0 or (
                w == 3
                and (
                    (b == 1 and groups[g][4] - 1 <= 0)
                    or by_person[p] - 1 < 0
                    or wins - 1 < baseline
                    or value - drop <= 0
                )
            ):
                damage += 1
    return dict(
        code=original,
        fees=len(paid),
        return_fees=sum(v[1] == 3 for v in paid),
        adopted=used,
        gain=wins,
        above=[value.numerator, value.denominator],
        cells=cells,
        protected=kept,
        by_cell=groups,
        people=by_person,
        passed=passed,
        fragile=damage,
    )


def ideal(events, base):
    if any(v[3] < 0 or v[4] <= 0 for v in base["by_cell"]):
        return None
    needs = {}
    for i, v in enumerate(base["by_cell"]):
        for world, amount in enumerate(v[:3]):
            if amount < 0:
                needs[world, i] = -amount
    for person, delta in enumerate(base["people"]):
        if delta < 0:
            needs[3, person] = -delta
    selected = [0] * 4
    surplus = Fraction()
    for _, g, w, _, p, d, s in sorted(events, key=lambda e: e[-1]):
        if d < 0:
            entry = w, (p if w == 3 else g)
            if needs.get(entry, 0) > 0:
                needs[entry] -= 1
                selected[w] += 1
                surplus -= s
    require(not any(needs.values()), "unfilled gaps")
    if not surplus and not any(v[-1] < 0 for v in events):
        return None
    return dict(by_world=selected, additional=int(not surplus), fees=sum(selected) + int(not surplus))


def recover(old, mid, fresh):
    batches = defaultdict(list)
    for j, block in enumerate((old, mid, fresh)):
        require(len(block) % 19 == 0, "row boundary")
        for k in range(0, len(block), 19):
            vote = block[k : k + 19]
            stage = (vote[2] - 9) // 24
            require(stage in ((0, 1), (2,), (3,))[j] and vote[0] in (0, 1), "stage")
            batches[vote[0], stage].append(vote)
    return batches


def review(rows, training):
    events = prepare(rows)
    totals = inequalities(events)
    output = {}
    pick = {}
    for name, choices in FAMILIES:
        current = tree(*totals, choices)
        pick[name] = current
        best = current["best"]
        pre = training[name]["best"] if training else best
        winning = recount(events, best[1]) if best else None
        if best:
            require(winning["passed"] and winning["fees"] == best[0], "winner")
        output[name] = dict(
            count=current["count"], optimal=winning, selected=recount(events, pre[1]) if pre else None
        )
    baseline = recount(events, int("1" * 16, 3))
    bill = ideal(events, baseline)
    primary = output["flex"]["selected"]
    stats = dict(
        events=len(events),
        by_world=[sum(ev[2] == w for ev in events) for w in range(4)],
        opportunities=totals[0],
        baseline=baseline,
        minimum=bill,
        controls=output,
        passed=bool(primary and primary["passed"] and primary["fees"] < len(events)),
    )
    return pick, stats


def check(old, mid, har, report, archive):
    parent = ROOT / "research/evidence/borrow-table.json"
    require(
        sha(ROOT / "research/QUERY_COST_PROTOCOL.md") == PROTOCOL and sha(parent) == PREVIOUS,
        "study inputs",
    )
    base = json.loads(parent.read_bytes())
    raw, source = history(old)
    require(sha(har) == source == base["har"], "HAR source")
    with gzip.open(mid, "rb") as f:
        earlier = f.read(19 * base["events"] + 1)
    require(
        len(earlier) == 19 * base["events"] and hashlib.sha256(earlier).hexdigest() == base["disputes"],
        "permutations 57-80",
    )
    with TemporaryDirectory() as tmp:
        fresh, trace = reconstruct(Path(tmp), har, range(81, 105))
    if archive is not None:
        with gzip.open(archive, "rb") as f:
            require(f.read(len(fresh) + 1) == fresh, "new disagreement")
    batches = recover(raw, earlier, fresh)
    selection = {}
    layouts = {}
    for arm, name in enumerate(("native", "dual64")):
        by_arm = {}
        table = None
        for j, block in enumerate(("fit", "repeat", "previous", "test")):
            rows = batches[arm, j]
            chosen, results = review(rows, selection.get(name))
            if j == 0:
                selection[name] = chosen
            if j < 3:
                table, recomputed, _ = evaluate(*counts(rows), table)
                require(
                    recomputed == base["layouts"][name]["stages"][("fit", "repeat", "new")[j]],
                    "prior table results",
                )
                require(
                    chosen["direct"]["count"] == recomputed["all"]["counts"][-1],
                    "historical feasible set",
                )
            by_arm[block] = results
            print("Counted", name, block, chosen["flex"], flush=True)
        layouts[name] = by_arm
    answer = dict(
        schema="tfcd.query-cost.v1",
        protocol=PROTOCOL,
        prior=PREVIOUS,
        har=source,
        events=len(fresh) // 19,
        streams=15360,
        ticks=15360 * 680,
        trace=trace,
        selection=dict(protocol=PROTOCOL, prior=PREVIOUS, chosen=selection),
        disputes=hashlib.sha256(fresh).hexdigest(),
        layouts=layouts,
        passed=all(x["test"]["passed"] for x in layouts.values()),
    )
    require(json.loads(report.read_bytes()) == answer, "different query cost study")
    print("Rebuilt and checked", answer["events"], "fresh disagreements.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("mid", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("archive", type=Path, nargs="?")
    args = cli.parse_args()
    check(args.old, args.mid, args.har, args.report, args.archive)
