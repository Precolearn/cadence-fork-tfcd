"""First alarms from a finite mixture of flips under time-invariant conditional label rates."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand
from tree_alarm_eval import ARMS, GROUPS, WIDTH, controls, parse
from tree_alarm_scores import CASES, route

from tfcd.artifacts import digest, write

ROOT = Path(__file__).resolve().parents[1]
PLAN = "e580975e637e6664e4c44af64d5983ceb5fc05d05b64c0ddc803f6692ddfcd2d"
PRIOR = "bcdb6247a804b6217cad8fc27bb3f9047a44886b3d9b6076e76381d5c75e15d2"
LEVELS = (2360, 500, 20)
TYPES = ("split", "error", "label")
NAMES = tuple(f"{k}-{z}" for k in TYPES for z in LEVELS)
MAIN = NAMES[0]


def table():
    # Only indices 0..n have probability mass. The extra slot is padding for -1 or n+1.
    mix = np.zeros((121, 122))
    best = np.ones_like(mix)
    for n in range(121):
        for k in range(n + 1):
            mix[n, k] = 1 / ((n + 1) * comb(n, k))
            if n:
                best[n, k] = (k / n) ** k * (1 - k / n) ** (n - k)
    return mix, best


MIX, BEST = table()


def raw(groups, labels):
    """S[n,j] uses n settled replies. Column j toggles report j, last column has no error."""
    size = len(groups)
    demand(
        size == len(labels)
        and 2 <= size <= 120
        and np.isin(groups, [0, 1]).all()
        and np.isin(labels, [0, 1]).all(),
        "binary",
    )
    axis = np.arange(size)
    eligible = (axis[None, :] >= 1) & (axis[None, :] < axis[:, None])
    numerator = eligible.astype(float)
    denominator = np.ones(size)
    parts = []
    for key in np.unique(groups):
        in_group = groups == key
        count = np.r_[0, in_group[:-1].cumsum()]
        yes = np.r_[0, (in_group * labels)[:-1].cumsum(dtype=np.int64)]
        # On the right of s all labels reverse. Ignore future cut points.
        u = np.where(eligible, (count - yes)[:, None] + (2 * yes - count)[None, :], 0)
        factor = MIX[count[:, None], u]
        null = BEST[count, yes]
        numerator *= factor
        denominator *= null
        parts.append((in_group, count, yes, u, factor, null))
    result = np.tile((numerator.sum(axis=1) / denominator)[:, None], (1, size + 1))
    for inside, count, yes, u, factor, null in parts:
        other = numerator / factor
        for sign in (1, -1):
            # For flip j, starts s<=j lose sign and starts s>j gain sign.
            ids = np.flatnonzero(inside & (labels == int(sign < 0)))
            if not len(ids):
                continue
            left = (other * MIX[count[:, None], u - sign]).cumsum(axis=1)
            right = (other * MIX[count[:, None], u + sign])[:, ::-1].cumsum(axis=1)[:, ::-1]
            after = np.column_stack((right[:, 1:], np.zeros(size)))
            bottom = (denominator / null) * BEST[count, yes + sign]
            changed = (left[:, ids] + after[:, ids]) / bottom[:, None]
            result[:, ids] = np.where(axis[:, None] > ids, changed, result[:, ids])
    demand(np.isfinite(result).all(), "finite")
    return result


def exact(groups, labels):
    null = Fraction(1)
    mass = Fraction()
    for key in set(groups):
        obs = [int(y) for g, y in zip(groups, labels, strict=True) if g == key]
        n = len(obs)
        k = sum(obs)
        null *= Fraction(k, n) ** k * Fraction(n - k, n) ** (n - k)
    for cut in range(1, len(labels)):
        term = Fraction(1)
        for key in set(groups):
            obs = [
                int(y) ^ int(i >= cut)
                for i, (g, y) in enumerate(zip(groups, labels, strict=True))
                if g == key
            ]
            term /= (len(obs) + 1) * comb(len(obs), sum(obs))
        mass += term
    return mass / null


def first(groups, labels):
    values = raw(groups, labels)
    clocks = []
    for threshold in LEVELS:
        alarm = values >= threshold
        for n, j in zip(*np.where(abs(values - threshold) < threshold * 1e-10), strict=True):
            word = labels[:n].copy()
            if j < n:
                word[j] ^= 1
            alarm[n, j] = exact(groups[:n], word) >= threshold
        clocks.append(np.where(alarm.any(axis=0), alarm.argmax(axis=0), len(labels)))
    return np.asarray(clocks, dtype="u1")


def timings(y, c):
    blank = np.zeros_like(y)
    return np.vstack([first(c, y), first(blank, y ^ c), first(blank, y)])


def describe(rows):
    labels = ["fixed", "fault", "change", "timely", "possible_false", "always_timely", "early", "missed"]
    stats = {}
    for j, k in enumerate(NAMES):
        counts = [0] * len(labels)
        for row in rows:
            n, cut = row[:2]
            a, b, c, u, v, w = row[2 + 6 * j : 8 + 6 * j]
            flags = (
                a < n,
                b < n,
                c < n,
                cut < c < n and c - cut <= 42,
                u < n,
                cut < v and w < n and w - cut <= 42,
                v <= cut,
                w == n or w - cut > 42,
            )
            counts = [s + int(f) for s, f in zip(counts, flags, strict=True)]
        stats[k] = dict(zip(labels, counts, strict=True))
    return stats


def inspect(y, c, cut, ledger):
    change = y.copy()
    change[cut:] ^= 1
    fixed = timings(y, c)
    flip = timings(change, c)
    ledger.update(c.tobytes() + fixed.tobytes() + flip.tobytes())
    row = [len(y), cut]
    for a, b in zip(fixed, flip, strict=True):
        row.extend(map(int, (a[-1], a[cut], b[-1], a.min(), b.min(), b.max())))
    return row


def panel(records, g):
    rows = []
    ledger = hashlib.sha256()
    tallies = np.zeros((len(NAMES), 2, 2, 3, 11), dtype=int)
    for ix in range(80):
        r = records[0, ix]
        group, model, cut = map(int, r[:3])
        demand((group, model) == (g + ix // 20, ix % 20) and 40 <= cut <= 77, "order")
        demand(np.array_equal(r[:-1440], records[1, ix, :-1440]), "histories")
        y, c = r[3:243].reshape(2, 120)
        step = inspect(y, c, cut, ledger)
        rows.append(step)
        live = records[:, ix, -1440:].reshape(2, 2, 3, 120, 2)
        for j in range(len(NAMES)):
            for h in range(2):
                for start in (0, 1):
                    tallies[j, h, start] += route(
                        c, live[h, start], y ^ start, cut, step[2 + 6 * j : 5 + 6 * j]
                    )
    actions = {}
    for j, method in enumerate(NAMES):
        per = {}
        for i, arm in enumerate(ARMS):
            outcomes = {}
            for k, key in enumerate(("A", "B")):
                world = {}
                for u, label in enumerate(CASES):
                    stats = tallies[j, i, k, u].tolist()
                    demand(stats[5] - stats[0] == stats[6] - stats[7], "account")
                    world[label] = dict(
                        totals=stats, passed=stats[8] == 0 and (u < 2 or stats[5] > stats[0])
                    )
                outcomes[key] = world
            per[arm] = outcomes
        actions[method] = per
    summary = describe(rows)
    primary = summary[MAIN]
    return dict(
        groups=[g, g + 3],
        rows=rows,
        clocks=ledger.hexdigest(),
        summary=summary,
        actions=actions,
        passed=primary["possible_false"] <= 4 and primary["always_timely"] >= 76,
    )


def score(wisdm, folder):
    prev = ROOT / "research/evidence/tree-alarm.json"
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        digest(prev) == PRIOR
        and trace == json.loads(prev.read_bytes())["trace"]
        and digest(ROOT / "research/SPLIT_ALARM_PROTOCOL.md") == PLAN
        and digest(wisdm) == trace["selection"]["wisdm"],
        "sources",
    )
    panels = {}
    for name, groups in GROUPS.items():
        count = len(groups) * 40
        with gzip.open(folder / (name + ".bin.gz")) as f:
            raw_data = f.read(count * WIDTH + 1)
        demand(
            len(raw_data) == count * WIDTH
            and hashlib.sha256(raw_data).hexdigest() == trace["blocks"][name]["records"],
            "input",
        )
        blocks = np.frombuffer(raw_data, "u1").reshape(2, -1, 80, WIDTH)
        panels[name] = []
        for j in range(blocks.shape[1]):
            result = panel(blocks[:, j], groups.start + 4 * j)
            print(name, j, result["summary"][MAIN], flush=True)
            panels[name].append(result)
    ledger = hashlib.sha256()
    individuals = {}
    coeff = {}
    for name, ((x, y, p, keep), _) in parse(wisdm).items():
        training = (p < 1630) & keep
        fit = hard.zscore(x[training], x)[0]
        coeff[name] = hard.ridge_fit(fit, y[training])
    for name, who, order, q, y in controls(wisdm):
        group = individuals.setdefault(name, {}).setdefault(order, dict(rows=[]))
        demand(who == 1630 + len(group["rows"]), "person")
        weights = coeff[name]
        c = (q @ weights[:-1] + weights[-1] > 0.5).astype("u1")
        group["rows"].append(inspect(y, c, (len(y) - 1) // 2, ledger))
    for equipment in individuals.values():
        for group in equipment.values():
            demand(len(group["rows"]) == 21, "all controls")
            group["summary"] = describe(group["rows"])
    return dict(
        schema="tfcd.split-alarm.v1",
        protocol=PLAN,
        parent=PRIOR,
        primary=MAIN,
        methods=list(NAMES),
        panels=panels,
        individuals=individuals,
        personal_clocks=ledger.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("wisdm", "folder", "out"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    demand(not args.out.exists(), "exists")
    write(args.out, score(args.wisdm, args.folder))
