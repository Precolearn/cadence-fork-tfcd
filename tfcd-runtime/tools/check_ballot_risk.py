"""Validate ballot order and enclose adaptive conditional probabilities independently."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np
from check_rotation import construct, deadlines
from check_silence import price, schedule_after
from check_single_fault import get_path, validate_times
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

LOCK = "5b724d749cd0a9205fda6ec60d328afdbc5b235de6758e92ef69e512ea5777ea"
PREVIOUS = "8d22abbd8aee0c2404debb6cb2f2ee8a51540b7eb71ce002074cfe47bbf21c46"
NUMS = [0, 10, 50, 100, 150, 200, 300, 500, 1000, 10000]
DEN = 1000000
UNIT = 10**18
OUT = 10**12


@lru_cache(maxsize=64)
def powers(p, size, round_up):
    delta = (DEN - 1) * int(round_up)
    x = [size]
    # The configured precision is much finer than the published resolution.
    for _ in range(2040):
        x.append((x[-1] * (DEN - p) + delta) // DEN)
    return x


def side(failed, slots, p, size, up):
    # If first wrong here, surviving to the end without another error takes N-k clean votes.
    correction = (DEN - 1) * int(up)
    pos = powers(p, size, up)
    neg = powers(p, size, not up)
    q = DEN - p
    low = high = choose = worst = size * failed
    for k in range(len(slots), 0, -1):
        total, harm = slots[k - 1]
        remaining = total - k
        if harm:
            certain = pos[remaining]
            possible = size
            choose = (q * choose + p * size + correction) // DEN
        else:
            certain = 0
            possible = size - neg[remaining]
        low = (q * low + p * certain + correction) // DEN
        high = (q * high + p * possible + correction) // DEN
        worst = max(worst, (q * worst + p * possible + correction) // DEN)
    return tuple(
        (x * UNIT + ((size - 1) if j in (1, 3) else 0)) // size
        for j, x in enumerate((low, high, choose, worst))
    )


def bounds(failed, slots, p):
    require(0 <= p <= DEN and all(idx <= n <= 2040 for idx, (n, _) in enumerate(slots, 1)), "vote timing")
    size = 10**36
    lower = side(failed, slots, p, size, False)
    upper = side(failed, slots, p, size, True)
    if lower != upper:
        # Every denominator divides this common power. Used only at rounding boundaries.
        size = DEN ** max([len(slots), *(n for n, _ in slots)])
        lower = side(failed, slots, p, size, False)
        upper = side(failed, slots, p, size, True)
    require(
        lower == upper and lower[0] <= lower[1] <= lower[3] and lower[0] <= lower[2] <= lower[3],
        "precision",
    )
    return lower


@lru_cache(maxsize=4096)
def rates(failed, slots):
    return [bounds(failed, slots, p) for p in NUMS]


def ledger(asked, given, sites, right, kept, times, plan):
    due = schedule_after(plan)
    nominal = price(asked[0], given[0], due)
    events = []
    fees = []
    recovered = deadlines(right, times)
    fail = not recovered[0].all()
    old = -1
    seen = []
    for index, t in enumerate(sites, 1):
        require(due[t] - old <= 16, "future gap")
        negative = not given[0, t]
        review = not all(seen[-3:])
        if not negative or review:
            paid = nominal + 1 + int(not negative and not review)
            damaged = fail
        else:
            paid = price(asked[index], given[index], due)
            damaged = bool(not recovered[index].all() or kept[index] < kept[0])
        fees.append(int(paid).to_bytes(2, "little"))
        events.append((int(paid), damaged))
        if negative or review:
            events.append((nominal + 1, fail))
        seen.append(bool(given[0, t]))
        old = int(t)
    require(len(events) == nominal, "second ballots")
    return fail, tuple(events), b"".join(fees)


def aggregate(founders):
    unit = UNIT ** len(founders)
    result = []
    for j in range(len(NUMS)):
        row = []
        for pos in range(4):
            chance = prod(UNIT - x[j][pos] for x in founders)
            n, rem = divmod(chance * OUT, unit)
            row.append(OUT - n - int(bool(rem) and pos % 2 == 0))
        result.append(row)
    return result


def summarize(items):
    if not items:
        return None
    tables = []
    for m in range(len(NUMS)):
        winners = []
        for col in range(4):
            best, neg = max((values[m][col], -i) for i, values in items)
            winners.append([best, (-neg) // 8, (-neg) % 8])
        tables.append(winners)
    limits = [10**9, 10**10, 5 * 10**10]
    threshold = []
    for k in (1, 3):
        record = []
        for limit in limits:
            eligible = [p for p, t in zip(NUMS, tables, strict=True) if t[k][0] <= limit]
            record.append(eligible[-1] if eligible else None)
        threshold.append(record)
    return dict(rows=len(items), bounds=tables, highest_ppm=threshold)


def reconstruct(path, base, key, reference):
    records = {}
    tape = hashlib.sha256()
    charges = hashlib.sha256()
    outcome = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for row in range(64):
            for shift in range(8):
                times, plan, y = construct(row, shift, base)
                cohort = []
                for i in range(20):
                    first = get_path(f, tape)
                    data = [first] + [get_path(f, tape) for _ in range(int(first[1].sum()))]
                    a, q, stored = np.stack(data).transpose(1, 0, 2)
                    valid = a == y[i]
                    sites, v = validate_times(q, valid, plan, 0)
                    held = (stored == base[(i + 10) % 20]).sum(1)
                    failed, slots, bill = ledger(q, v, sites, valid, held, times, plan)
                    charges.update(bill)
                    cohort.append(rates(failed, slots))
                scores = aggregate(cohort)
                for record in scores:
                    for number in record:
                        outcome.update(number.to_bytes(8, "little"))
                n = 8 * row + shift
                require(
                    scores[0] == [OUT * int(reference["layouts"][key]["rows"][n][1] != 0)] * 4, "baseline"
                )
                records[n] = scores
            print("Validated risk", key, row, flush=True)
        require(f.read(1) == b"", "archive tail")
    prior = reference["layouts"][key]
    require(tape.hexdigest() == prior["trace"] and charges.hexdigest() == prior["costs"], "branch source")
    return dict(
        anchor=records[0],
        aggregate=outcome.hexdigest(),
        all=summarize(list(records.items())),
        equal=summarize([(n, r) for n, r in records.items() if n // 64 == n // 8 % 8]),
        qualified=summarize([(n, r) for n, r in records.items() if n // 8 in reference["common"]]),
    )


def verify(paths, phase, summary):
    require(sha(ROOT / "research/BALLOT_RISK_PROTOCOL.md") == LOCK, "risk plan")
    reference = json.loads(phase.read_bytes())
    require(reference["protocol"] == PREVIOUS, "clock source")
    _, x, _ = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    data = {
        name: reconstruct(path, base, name, reference)
        for name, path in zip(("native", "dual64"), paths, strict=True)
    }
    expected = dict(
        schema="tfcd.ballot-risk.v1",
        protocol=LOCK,
        rotation=sha(phase),
        scale=OUT,
        founder_scale=UNIT,
        rates_ppm=NUMS,
        limits=[10**9, 10**10, 5 * 10**10],
        columns=["iid_lo", "iid_hi", "conditional_lo", "conditional_hi"],
        layouts=data,
    )
    require(json.loads(summary.read_bytes()) == expected, "risk endpoints or worst cases")
    print("Verified all 40,960 row endpoints and phase summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledgers", nargs=2, type=Path)
    parser.add_argument("rotation", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    verify(args.ledgers, args.rotation, args.summary)
