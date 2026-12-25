"""Enumerate every order of the reported winners at fixed disagreement times."""

import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from fault_eval import demand
from weight_action_scores import ARMS, LOG, ROOT, WIRES, histories, partition, read_part

from tfcd.artifacts import digest, write

PLAN = "d6a6f22697eb3082605c516e47a4cd89fdacd543fcfdce35f60ebf2ae17835ef"
PARENT = "c609e01af25653b51ae2e9e683a45f9ddab6e495d25c3afc312ce5bec4334afa"
# For 2 ln 2 = 4 sum 3^(-2i-1)/(2i+1), the remaining terms shrink at least geometrically.
LOW = 1386294361119890618834464242916353
SCALE = 10**33
FLAGS = ("h", "ch", "both", "last_h", "last_ch", "end_h", "end_ch", "behind")
CONTROLS = ("original", "dense", "strict")
METRICS = (
    "count",
    "take",
    "gain",
    "return_gain",
    "lost",
    "personal",
    "over_h",
    "over_ch",
    "flips",
    "mistakes",
)


def bracket():
    total = sum(Fraction(4, (2 * i + 1) * 3 ** (2 * i + 1)) for i in range(40))
    upper = total + Fraction(9, 8) * Fraction(4, 81 * 3**81)
    demand(LOW < total * SCALE < upper * SCALE < LOW + 1, "log bound")


def exceeds(n, d):
    lo = (LOW + 1) * d
    value = n * SCALE
    demand(value <= LOW * d or value >= lo, "indeterminate")
    return value >= lo


def rerun(ticks, bits, threshold=0):
    # H-minus-CH losses and the two action excesses share one denominator.
    last = ticks[0]
    margin = h = ch = balance = 0
    unit = 1
    seen = bytearray()
    passed = [False, False]
    first = None
    moves = 0
    prior = bits[0]
    low = False
    for tick, bit in zip(ticks, bits, strict=True):
        gap = tick - last
        k = 9**gap
        margin *= k
        unit *= 10**gap
        choose = int(margin > threshold * unit)
        seen.append(choose)
        sign = 2 * bit - 1
        balance += choose * sign
        low = low or balance < 0
        margin += sign * unit
        h = h * k - choose * sign * unit
        ch = ch * k + (1 - choose) * sign * unit
        demand(ch - h == margin, "loss difference")
        moves += int(prior != bit)
        if exceeds(h, unit):
            if first is None:
                first = moves
            passed[0] = True
        passed[1] |= exceeds(ch, unit)
        last, prior = tick, bit
    end = 679 - last
    demand(end >= 0, "end")
    flags = (
        *passed,
        all(passed),
        exceeds(h, unit),
        exceeds(ch, unit),
        exceeds(h * 9**end, unit * 10**end),
        exceeds(ch * 9**end, unit * 10**end),
        low,
    )
    return moves, flags, first, bytes(seen)


@lru_cache(maxsize=256)
def permutations(n, k):
    demand(1 <= n <= 13 and 0 <= k <= n, "length")
    rows = []
    for indexes in combinations(range(n), k):
        value = bytearray(n)
        for j in indexes:
            value[j] = 1
        rows.append(bytes(value))
    demand(len(rows) == len(set(rows)) == math.comb(n, k), "cardinality")
    return rows


def summarize(ticks, bits):
    base = rerun(ticks, bits)
    ns = base[0]
    outcomes = [rerun(ticks, b)[:2] for b in permutations(len(bits), sum(bits))]
    flip = [v[0] for v in outcomes]
    a, b = min(flip), max(flip)
    conditions = [outcomes, [x for x in outcomes if x[0] == a], [x for x in outcomes if x[0] == b]]
    avgs = []
    for group in conditions:
        avgs.append(
            [Fraction(sum(int(res[i]) for _, res in group), len(group)) for i in range(len(FLAGS))]
        )
    opposite = [v for v, f in outcomes if f[0] != base[1][0]]
    same = [v for v, f in outcomes if f[0] == base[1][0]]
    contrast = [
        bool(opposite),
        any(v < ns for v in same),
        any(v > ns for v in same),
        any(v < ns for v in opposite),
        any(v > ns for v in opposite),
    ]
    return base, len(outcomes), avgs, contrast


def rational(x):
    return [x.numerator, x.denominator]


def report(paths, required):
    lengths = Counter()
    by_flips = Counter()
    first = Counter()
    changed = [[0] * 5 for _ in range(2)]
    observed = [0] * len(FLAGS)
    expected = [[Fraction() for _ in FLAGS] for _ in range(3)]
    controls = {k: [0] * len(METRICS) for k in CONTROLS}
    signatures = {k: hashlib.sha256() for k in CONTROLS}
    total = 0
    for world, _, events, (actions, _, _) in paths:
        times = tuple(v[0] for v in events)
        labels = bytes(v[3] for v in events)
        lengths[len(times)] += 1
        base, n, means, contrast = summarize(times, labels)
        demand(base[3] == bytes(w[0] for w in actions), "prior decisions")
        by_flips[base[0]] += 1
        if base[2] is not None:
            first[base[2]] += 1
        total += n
        for g in range(3):
            for k, v in enumerate(means[g]):
                expected[g][k] += v
        for k, flag in enumerate(base[1]):
            observed[k] += int(flag)
        for k, c in enumerate(contrast):
            changed[int(base[1][0])][k] += int(c)
        dense = tuple(range(len(times)))
        for name, (flips, flags, _, choices) in zip(
            CONTROLS, (base, rerun(dense, labels), rerun(times, labels, 1)), strict=True
        ):
            signatures[name].update(choices)
            net = 0
            dip = harm = False
            people = Counter()
            wrong = 0
            for choice, (_, person, z, _) in zip(choices, events, strict=True):
                points = choice * (2 * z - 1)
                net += points
                people[person] += points
                harm |= people[person] < 0
                dip |= net < 0
                wrong += int(choice != z)
            row = (
                1,
                sum(choices),
                net,
                net if world == 3 else 0,
                dip,
                harm,
                flags[0],
                flags[1],
                flips,
                wrong,
            )
            for i, val in enumerate(row):
                controls[name][i] += int(val)

    def dist(c):
        return [c[i] for i in range(14)]

    return dict(
        lengths=dist(lengths),
        switches=dist(by_flips),
        first=dist(first),
        required=required,
        observed=observed,
        orders=total,
        change=changed,
        controls=controls,
        moves={k: v.hexdigest() for k, v in signatures.items()},
        expected=[[rational(z) for z in r] for r in expected],
    )


def examples():
    rows = {}
    for name, times, labels in [
        ("once", (0, 1, 7, 8), (1, 1, 0, 0)),
        ("apart", range(0, 294, 7), [1, 0] * 21),
        ("consecutive", range(42), [1, 0] * 21),
        ("alwaysC", range(42), [1] * 42),
        ("alwaysH", range(42), [0] * 42),
    ]:
        moves, flags, first, choices = rerun(times, labels)
        rows[name] = dict(
            switches=moves,
            flags=list(flags),
            first=first,
            actions=list(choices),
            wrong=sum(a != b for a, b in zip(choices, labels, strict=True)),
        )
    return rows


def score(folder):
    bracket()
    ev = ROOT / "research/evidence"
    ref = ev / "weight-action.json"
    log = ev / "qualified-check.json"
    demand(
        digest(ev.parent / "ORDER_EFFECT_PROTOCOL.md") == PLAN
        and digest(ref) == PARENT
        and digest(log) == LOG
        and digest(ev / "realized-reserve.json") == WIRES,
        "sources",
    )
    checked = json.loads(ref.read_bytes())
    record = json.loads(log.read_bytes())["trace"]
    demand(record == json.loads((folder / "trace.json").read_bytes()), "input")
    panels = {}
    for tag, info in record["trials"].items():
        data = read_part(folder / (tag + ".bin.gz"), info)
        panels[tag] = {}
        for j, arm in enumerate(ARMS):
            raw = data[data[:, 0] == j]
            _, _, goal, part = partition(raw)
            old = checked["panels"][tag][arm]
            stats = report(histories(raw, part, info["origin"]), int(goal[190]))
            demand(
                stats["moves"]["original"] == old["methods"]["clock"]["moves"]
                and stats["observed"][:2] == old["diagnostic"]["reported"]["above"][4:]
                and sum(stats["lengths"]) == old["paths"]
                and stats["required"] == old["required"],
                "paired reference",
            )
            print(tag, arm, stats["orders"], stats["observed"][:2], flush=True)
            panels[tag][arm] = stats
    return dict(
        schema="tfcd.order-effect.v1",
        protocol=PLAN,
        parent=PARENT,
        log=LOG,
        wire=WIRES,
        flags=list(FLAGS),
        metrics=list(METRICS),
        conditions=["all", "fewest", "most"],
        contrast=["either", "less_same", "more_same", "less_opposite", "more_opposite"],
        panels=panels,
        examples=examples(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qualified", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "output")
    write(args.out, score(args.qualified))
