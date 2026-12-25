"""Exact probabilities through the first raw error and a conditional second-error envelope."""

import argparse
import gzip
import hashlib
import json
import struct
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np
from fault_eval import demand
from review_window_eval import history, timely
from rotation_eval import LAYOUTS, PROTOCOL, ROOT, clock, sources
from silence_scores import bills, next_planned
from single_fault_scores import read_family

from tfcd.artifacts import digest, fixture, write

DESIGN = "5b724d749cd0a9205fda6ec60d328afdbc5b235de6758e92ef69e512ea5777ea"
RATES = (0, 10, 50, 100, 150, 200, 300, 500, 1000, 10000)
D = 10**6
PERSON = 10**18
SCALE = 10**12
LIMITS = (SCALE // 1000, SCALE // 100, SCALE // 20)


def events(batch, target, hold, cuts, plan):
    a, q, answers = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(q[0])
    right = a == target
    correct = right[0, sites]
    recent = history(correct) <= 3
    extra = (~correct) | recent
    protected = correct | recent
    due = next_planned(plan)
    demand(np.all(due[sites] - np.r_[-1, sites[:-1]] <= 16), "unexpected spacing")
    _, charges = bills(q, right, sites, due, extra, protected)
    total = len(sites) + int(extra.sum())
    times = timely(right, cuts)
    held = (answers == hold).sum(axis=1)
    clean = not bool(times[0].all())
    harmful = np.where(protected, clean, (~times[1:].all(axis=1)) | (held[1:] < held[0]))
    positions = np.arange(len(sites)) + np.r_[0, np.cumsum(extra[:-1])]
    cost = np.full(total, total + 1, dtype="<u2")
    cost[positions] = np.frombuffer(charges, dtype="<u2")
    loss = np.full(total, clean, bool)
    loss[positions] = harmful
    demand(np.all(cost > np.arange(total)), "impossible ballot count")
    # A wrong second vote triggers exactly one more correct, deciding vote.
    return clean, tuple(cost.tolist()), tuple(loss.tolist()), charges


@lru_cache(maxsize=8192)
def power(base, n):
    return base**n


def person(clean, prices, harm, rate):
    n = len(prices)
    demand(
        len(harm) == n and 0 <= rate <= D and all(c >= k for k, c in enumerate(prices, 1)), "event tree"
    )
    m = max([n, *prices])
    alpha = D - rate
    whole = power(D, m)
    empty = power(alpha, n) * power(D, m - n)
    by_bad = empty * clean
    by_good = empty * (not clean)
    base = power(D, m - n)
    worst = base * clean
    for k in range(n, 0, -1):
        count = prices[k - 1]
        align = power(D, m - count)
        mass = rate * power(alpha, count - 1) * align
        if harm[k - 1]:
            by_bad += mass
            branch = base
        else:
            by_good += mass
            branch = base - power(alpha, count - k) * align
        worst = D * worst + rate * max(branch - worst, 0)
        base *= D
    defects = sum(harm)
    possible = whole if clean else whole - power(alpha, defects) * power(D, m - defects)
    demand(0 <= by_bad <= whole - by_good <= worst <= whole and by_bad <= possible <= worst, "order")
    return tuple(
        (v * PERSON + (whole - 1 if idx % 2 else 0)) // whole
        for idx, v in enumerate([by_bad, whole - by_good, possible, worst])
    )


@lru_cache(maxsize=4096)
def all_rates(clean, prices, harm):
    return [person(clean, prices, harm, p) for p in RATES]


def joint(profiles):
    result = []
    whole = PERSON ** len(profiles)
    for column in zip(*profiles, strict=True):
        values = []
        for idx, group in enumerate(zip(*column, strict=True)):
            event = whole - prod(PERSON - x for x in group)
            values.append((event * SCALE + (whole - 1 if idx % 2 else 0)) // whole)
        result.append(values)
    return result


def envelope(records, allowed):
    if not allowed:
        return None
    table = []
    for index, _ in enumerate(RATES):
        best = []
        for k in range(4):
            pos = max(allowed, key=lambda a: records[a][index][k])
            best.append([records[pos][index][k], *divmod(pos, 8)])
        table.append(best)
    rates = [
        [
            max(
                (p for p, items in zip(RATES, table, strict=True) if items[j][0] <= threshold),
                default=None,
            )
            for threshold in LIMITS
        ]
        for j in (1, 3)
    ]
    return dict(rows=len(allowed), bounds=table, highest_ppm=rates)


def read_group(f, row, shift, base, tape, fees):
    cuts, plan = clock(row, shift)
    speakers = []
    for i in range(20):
        target = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
        batch = read_family(f, tape)
        fail, cost, risk, invoice = events(batch, target, base[(i + 10) % 20], cuts, plan)
        fees.update(invoice)
        speakers.append(all_rates(fail, cost, risk))
    return joint(speakers)


def study(path, layout, reference, base):
    tape, fees, table = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    sets = []
    original = reference["layouts"][layout]
    with gzip.open(path, "rb") as src:
        for row in range(64):
            for shift in range(8):
                result = read_group(src, row, shift, base, tape, fees)
                loss = int(original["rows"][8 * row + shift][1] > 0) * SCALE
                demand(result[0] == [loss] * 4, "zero-error world")
                sets.append(result)
                for cell in result:
                    table.update(struct.pack("<4Q", *cell))
            print("Charged", layout, row, flush=True)
        demand(not src.read(1), "unexpected tail")
    demand(
        tape.hexdigest() == original["trace"] and fees.hexdigest() == original["costs"], "phase inputs"
    )
    return dict(
        aggregate=table.hexdigest(),
        anchor=sets[0],
        all=envelope(sets, range(512)),
        equal=envelope(sets, [i for i in range(512) if (i // 8) % 9 == 0]),
        qualified=envelope(sets, [i for i in range(512) if i // 8 in reference["common"]]),
    )


def compute(paths, rotation):
    sources()
    demand(digest(ROOT / "research/BALLOT_RISK_PROTOCOL.md") == DESIGN, "bound design")
    reference = json.loads(rotation.read_bytes())
    demand(reference["protocol"] == PROTOCOL, "rotation")
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    layouts = {k: study(p, k, reference, base) for k, p in zip(LAYOUTS, paths, strict=True)}
    return dict(
        schema="tfcd.ballot-risk.v1",
        protocol=DESIGN,
        rotation=digest(rotation),
        scale=SCALE,
        founder_scale=PERSON,
        rates_ppm=list(RATES),
        limits=list(LIMITS),
        columns=["iid_lo", "iid_hi", "conditional_lo", "conditional_hi"],
        layouts=layouts,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledgers", nargs=2, type=Path)
    cli.add_argument("rotation", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    write(options.output, compute(options.ledgers, options.rotation))
