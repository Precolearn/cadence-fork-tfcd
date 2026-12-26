"""Exact partial truth certificates, randomized audits and delayed disclosure examples."""

import argparse
import hashlib
import json
from fractions import Fraction
from functools import cache
from itertools import product
from math import comb
from pathlib import Path

from fault_eval import demand, save
from single_fault_eval import ROOT

from tfcd.artifacts import digest

PLAN = "e370d9e01efd8fdbbf5e6be1feaf0bcecd5c8a35bca1ff2d2f71b9ac24d0510b"
PARENT = "c4a57aa1aedd18bf60328b91ddf45f415d49c3eb4ae3b7b418d0bbc66313918c"
STUDY = ROOT / "research/TRUTH_COST_PROTOCOL.md"
BILLS = ROOT / "research/evidence/ballot-budget.json"


def verdict(low, high, limit):
    return 2 if low > limit else 1 if high <= limit else 0


def bounds(records, width):
    """Each row contains votes followed by a trusted truth. -1 means missing.

    Only delivered votes can be counted. A missing pair has no observed
    error but cannot serve as a certificate about either pending vote.
    """
    possible = 1
    seen = False
    forced = optional = missing = 0
    for row in records:
        demand(len(row) == width + 1 and width in (2, 3) and all(k in (-1, 0, 1) for k in row), "vote")
        vote = [k for k in row[:-1] if k >= 0]
        truth = row[-1]
        zeros = vote.count(0)
        ones = vote.count(1)
        missing += width - len(vote)
        if truth < 0:
            possible = (possible << ones) | (possible << zeros)
        else:
            possible <<= zeros if truth == 1 else ones
        if len(vote) != width:
            continue
        split = zeros > 0 and ones > 0
        accepted = not split or (width == 3 and seen)
        seen |= split
        if accepted:
            if truth < 0:
                optional += 1
            elif (ones > zeros) != truth:
                forced += 1
    low = (possible & -possible).bit_length() - 1
    high = possible.bit_length() - 1
    return (
        possible,
        low,
        high,
        missing,
        verdict(low, high, width - 1),
        forced,
        forced + optional,
        verdict(forced, forced + optional, 0),
    )


def census(width, max_length):
    names = [-1, 0, 1]
    per = [(*raw, t) for raw in product(names if width == 2 else (0, 1), repeat=width) for t in names]
    total = 0
    hist = [[0] * 3 for _ in range(3)]
    stamp = hashlib.sha256()
    gaps = 0
    for size in range(1, max_length + 1):
        for record in product(per, repeat=size):
            row = bounds(record, width)
            gaps += int(row[0].bit_count() != row[2] - row[1] + 1)
            hist[row[4]][row[-1]] += 1
            stamp.update(row[0].to_bytes(2, "little") + bytes(row[1:]))
            total += 1
    return dict(paths=total, trace=stamp.hexdigest(), histogram=hist, gaps=gaps)


def relevant(q, s):
    demand(0 <= s <= q, "splits")
    if s > 2:
        return 0
    return q - int(s == 1)


def minimum(n, den=20):
    return n - n // den


def ratio(a, b):
    x = Fraction(a, b)
    return [x.numerator, x.denominator]


def one_file(q, s):
    sites = relevant(q, s)
    levels = {}
    for cost in (30, 100, 200):
        levels[str(cost)] = ratio(max(0, sites - cost), sites) if sites else [0, 1]
    return dict(
        split=s,
        already_over=s >= 3,
        required=sites,
        at95=minimum(sites),
        at99=minimum(sites, 100),
        accepted=q - int(s > 0),
        miss=levels,
    )


def reveal(q, m, before):
    """Worst joint probability of exceeding two errors and hiding them.

    Count successful paths among the equally likely size-m audit subsets.
    State is true errors, lowest proved errors, and the remaining draws.
    """
    demand(0 <= m <= q, "draws")

    @cache
    def solve(n, left, actual, proved):
        if left < 0 or left > n or proved > 2:
            return 0
        if actual > 2:
            return comb(n, left)
        if n == 0:
            return 0
        options = []
        for wrong in range(4):
            selected = solve(n - 1, left - 1, actual + wrong, proved + wrong)
            ignored = solve(n - 1, left, actual + wrong, proved + min(wrong, 3 - wrong))
            options.append((selected, ignored))
        if before:
            return sum(max(column) for column in zip(*options, strict=True))
        return max(sum(pair) for pair in options)

    answer = ratio(solve(q, m, 0, 0), comb(q, m))
    solve.cache_clear()
    return answer


@cache
def count_sums(b, k, cap):
    """Inclusion and exclusion for b positive ranks bounded by k."""
    if cap < b:
        return 0
    if cap >= b * k:
        return k**b
    return sum((-1) ** i * comb(b, i) * comb(cap - i * k, b) for i in range((cap - b) // k + 1))


def successes(n, k, b, cap):
    demand(n >= b >= 1 and k >= 1, "population")
    return sum(comb(g + b - 1, b - 1) * count_sums(b, k, cap - g * k) for g in range(n - b + 1))


def first_passing(upper, passes):
    low, high = -1, upper
    while low + 1 < high:
        mid = (low + high) // 2
        if passes(mid):
            high = mid
        else:
            low = mid
    demand(passes(high) and (high == 0 or not passes(high - 1)), "threshold")
    return high


def all_found(n, k, b):
    total = comb(n, b) * k**b

    def count(cap):
        return successes(n, k, b, cap)

    limit = first_passing(n * k, lambda x: 20 * count(x) >= 19 * total)
    return dict(bad=b, minimum=limit, at=ratio(count(limit), total), below=ratio(count(limit - 1), total))


def static_hits(n, k, cap):
    low, more = divmod(cap, n)
    return (low + 1) ** more * low ** (n - more)


def catch_one(n, k, b):
    # Allocate all available checks to a random file before beginning
    # another. Under a uniform placement this minimizes the no-hit count.
    def none(cap):
        full, rem = divmod(cap, k)
        untouched = n - full
        if untouched < b:
            return 0
        return comb(untouched, b) * k - comb(untouched - 1, b - 1) * rem

    limit = first_passing(n * k, lambda m: 20 * none(m) <= comb(n, b) * k)
    pooled = first_passing(n * k, lambda m: 20 * comb(n * k - m, b) <= comb(n * k, b))
    uniform = first_passing(k, lambda m: 20 * (k - m) ** b <= k**b)
    return dict(bad=b, any=limit, pooled=pooled, per_file=uniform)


def batch(n, k):
    plans = [all_found(n, k, b) for b in range(1, n + 1)]
    cap = max(row["minimum"] for row in plans)
    fixed = first_passing(n * k, lambda m: 20 * static_hits(n, k, m) >= 19 * k**n)
    return dict(
        n=n,
        k=k,
        found=plans,
        limit=cap,
        hardest=[r["bad"] for r in plans if r["minimum"] == cap],
        each=minimum(k),
        static=fixed,
        first=[catch_one(n, k, b) for b in (1, 5, 20, n)],
    )


def actual():
    data = json.loads(BILLS.read_bytes())
    rows = []
    for item in data["panels"]:
        q = item["checked"]["cases"] - 1
        ignored, rem = divmod(item["first"]["tail"], 3)
        demand(not rem and q * 3 == item["first"]["clean"], "paid votes")
        paid = q - ignored
        rows.append(
            dict(
                phase=item["phase"],
                founder=item["founder"],
                issued=q,
                arrived=paid,
                bound95=[minimum(relevant(paid, s)) for s in range(3)],
            )
        )
    demand(len(rows) == 80, "recipients")
    return rows


def study():
    demand(digest(STUDY) == PLAN and digest(BILLS) == PARENT, "inputs")
    return dict(
        schema="tfcd.truth-cost.v1",
        protocol=PLAN,
        parent=PARENT,
        measured=actual(),
        two=census(2, 3),
        three=census(3, 4),
        single=[one_file(235, s) for s in range(4)],
        before=reveal(235, 224, True),
        after=reveal(235, 224, False),
        sealed=ratio(11, 235),
        batch=batch(80, 235),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "output")
    save(args.output, study())
