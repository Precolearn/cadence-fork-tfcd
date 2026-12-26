"""Complete each possible truth assignment, replay reveal-order games and count file-rank sums."""

import argparse
import hashlib
import json
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, product
from math import ceil, comb
from pathlib import Path

from check_validity import ROOT, require, sha


def variants(row, n):
    cast = [x for x in row[:-1] if x != -1]
    trusted = row[-1]
    accepted = []
    for real in (0, 1):
        if trusted in (-1, real):
            accepted.append((sum(v != real for v in cast), real))
    issued = None if len(cast) < n else min(cast) if min(cast) == max(cast) else 2
    return accepted, issued


def complete(ledger, n):
    """Do not use the shortcut based on the number of split votes."""
    alternatives = []
    first = True
    accepted = []
    missing = 0
    for row in ledger:
        options, choice = variants(row, n)
        missing += row[:-1].count(-1)
        alternatives.append(options)
        if choice == 2:
            choice = None if n == 2 or first else sorted(row[:-1])[1]
            first = False
        accepted.append(choice)
    counts = set()
    errors = set()
    for world in product(*alternatives):
        counts.add(sum(out[0] for out in world))
        errors.add(
            sum(
                value is not None and truth[1] != value
                for value, truth in zip(accepted, world, strict=True)
            )
        )

    def flag(vals, limit):
        return (
            {True: 1, False: 2}[next(iter(vals)) <= limit] if len({x <= limit for x in vals}) == 1 else 0
        )

    return (
        sum(1 << x for x in counts),
        min(counts),
        max(counts),
        missing,
        flag(counts, n - 1),
        min(errors),
        max(errors),
        flag(errors, 0),
    )


def scan(n):
    base = (0, 1) if n == 3 else (-1, 0, 1)
    rows = list(product(*([base] * n), (-1, 0, 1)))
    h = hashlib.sha256()
    records = holes = 0
    hist = [[0] * 3 for _ in range(3)]
    for q in range(1, n + 2):
        for ledger in product(rows, repeat=q):
            values = complete(ledger, n)
            hist[values[4]][values[7]] += 1
            records += 1
            holes += int(values[2] - values[1] + 1 != values[0].bit_count())
            h.update(bytes([values[0] % 256, values[0] // 256, *values[1:]]))
    return dict(paths=records, trace=h.hexdigest(), histogram=hist, gaps=holes)


def first(q, threshold):
    return next(m for m in range(q + 1) if threshold(m))


def as_pair(x):
    return [x.numerator, x.denominator]


def audit_sites(votes):
    # Starting with each individual truth equal to its local majority,
    # test whether changing a single truth suffices for rejection.
    required = []
    base = sum(min(v, 3 - v) for v in votes)
    if base > 2:
        return None
    for i, ones in enumerate(votes):
        if base + abs(3 - 2 * ones) > 2:
            required.append(i)
    return required


def file(q, s):
    possible = audit_sites([1] * s + [3] * (q - s))
    k = len(possible or [])
    misses = {str(m): as_pair(Fraction(max(k - m, 0), max(1, k))) for m in (30, 100, 200)}
    return dict(
        split=s,
        already_over=possible is None,
        required=k,
        at95=ceil(Fraction(k * 19, 20)),
        at99=ceil(Fraction(k * 99, 100)),
        accepted=q - bool(s),
        miss=misses,
    )


def draws(q, m):
    # Exact attainable value, two split items followed by unanimity padding
    # on the missed branch, otherwise a false unanimous item.
    if q < 2:
        return Fraction(q - m, q)
    return 1 - Fraction(m * (m - 1), q * (q - 1))


def revealed_value(q, m, before):
    """Finite game enumerating every possible count of wrong votes against a random audit.

    The adversary can condition only on checks already revealed. Use bottom-up
    probabilities rather than the recursion on the number of winning subsets.
    """
    states = [(truth, public) for truth in range(4) for public in range(truth + 1)]
    values = {(0, real, proved): Fraction(int(real > 2 and proved <= 2)) for real, proved in states}
    for n in range(1, q + 1):
        fresh = {}
        for left in range(max(0, m - (q - n)), min(m, n) + 1):
            for real, proved in states:
                result = [[], []]
                for fake in (0, 1, 2, 3):
                    for found in (0, 1):
                        weight = left if found else n - left
                        spent = proved + (fake if found else int(fake in (1, 2)))
                        value = values.get((left - found, min(3, real + fake), min(3, spent)), 0)
                        result[found].append(value * weight)
                hit = sum(map(max, result)) if before else max(map(sum, zip(*result, strict=True)))
                fresh[left, real, proved] = Fraction(hit, n)
        values = fresh
    return values[m, 0, 0]


@cache
def extrema(sizes, bad, budget):
    """Count winning placements. Check every legal next file, including for unequal sizes."""
    if bad == 0:
        return 1, 1
    if budget == 0 or bad > len(sizes):
        return 0, 0
    choices = []
    for k in set(sizes):
        other = list(sizes)
        other.remove(k)
        low, high = extrema(tuple(other), bad - 1, budget - 1)
        if k > 1:
            other.append(k - 1)
        a, c = extrema(tuple(sorted(other)), bad, budget - 1)
        choices.append((low + a, high + c))
    return min(x for x, _ in choices), max(y for _, y in choices)


def end_ranks(n, k):
    """Cumulative number of placements by rank of the last detected file."""
    ways = [1]
    for b in range(1, n + 1):
        next_ways = [0] * (len(ways) + k)
        rolling = 0
        for t in range(1, len(next_ways)):
            if t - 1 < len(ways):
                rolling += ways[t - 1]
            if t > k:
                rolling -= ways[t - 1 - k]
            next_ways[t] = rolling
        ways = next_ways
        accum = []
        total = 0
        for v in ways:
            total += v
            accum.append(total)
        require(total == k**b, "rank placements")
        yield b, accum


def scores(n, k, b, cumulative, limit):
    return sum(
        comb(r - 1, b - 1) * cumulative[min(b * k, limit - (r - b) * k)]
        for r in range(b, n + 1)
        if limit >= (r - b) * k
    )


def small_games():
    examined = 0
    for n in range(1, 6):
        for sizes in combinations_with_replacement(range(1, 5), n):
            for b in range(1, n + 1):
                for m in range(sum(sizes) + 1):
                    low, high = extrema(sizes, b, m)
                    require(low == high, "filing order")
                    if sizes[0] == sizes[-1]:
                        c = list(end_ranks(b, sizes[0]))[-1][1]
                        require(scores(n, sizes[0], b, c, m) == low, "uniform formula")
                    examined += 1
    return examined


def first_witness(n, k, b):
    # Condition on whether the incompletely searched file is among b.
    def allocation(limit):
        full = limit // k
        partial = limit % k
        other = max(n - full - 1, 0)
        if full == n:
            return Fraction(1)
        miss = comb(other, b) + comb(other, b - 1) * Fraction(k - partial, k)
        return 1 - miss / comb(n, b)

    def product_left(count, num):
        out = 1
        for v in range(count - num + 1, count + 1):
            out *= v
        return out

    quota = first(k, lambda x: Fraction(k - x, k) ** b <= Fraction(1, 20))
    pool = first(n * k, lambda x: 20 * product_left(n * k - x, b) <= product_left(n * k, b))
    whole = first(n * k, lambda x: allocation(x) >= Fraction(19, 20))
    return dict(bad=b, any=whole, pooled=pool, per_file=quota)


def batch(n, k):
    result = []
    for b, cumulative in end_ranks(n, k):
        total = comb(n, b) * k**b

        def at(limit, b=b, cumulative=cumulative, total=total):
            return Fraction(scores(n, k, b, cumulative, limit), total)

        # Monotone search with a different initial point.
        cursor = 0
        jump = 1 << (n * k).bit_length()
        while jump:
            if cursor + jump < n * k and at(cursor + jump) < Fraction(19, 20):
                cursor += jump
            jump //= 2
        result.append(
            dict(bad=b, minimum=cursor + 1, at=as_pair(at(cursor + 1)), below=as_pair(at(cursor)))
        )
    cap = max(r["minimum"] for r in result)
    # Refill one of the files with the smallest current quota until the
    # balanced product covers at least 95% of the one-per-file placements.
    limit = n * k
    empty = 0
    while empty < n and 20 * (k - 1) ** (empty + 1) >= 19 * k ** (empty + 1):
        empty += 1
    require(empty < n and k > 1, "fixed quota region")
    return dict(
        n=n,
        k=k,
        found=result,
        limit=cap,
        hardest=[r["bad"] for r in result if r["minimum"] == cap],
        each=ceil(Fraction(19 * k, 20)),
        static=limit - empty,
        first=[first_witness(n, k, b) for b in (1, 5, 20, n)],
    )


def measured():
    raw = json.loads((ROOT / "research/evidence/issued-outcome.json").read_bytes())["inputs"]["counts"]
    paid = json.loads((ROOT / "research/evidence/ballot-budget.json").read_bytes())["panels"]
    rows = []
    for i in range(80):
        q = raw[i][0]
        require(paid[i]["first"]["clean"] == 3 * q and paid[i]["first"]["tail"] == 3, "lengths")
        bounds = [file(q - 1, j)["at95"] for j in range(3)]
        rows.append(dict(phase=i // 20, founder=200 + i % 20, issued=q, arrived=q - 1, bound95=bounds))
    return rows


def verify(report):
    games = small_games()
    reveal = 0
    for q in range(1, 10):
        for m in range(q + 1):
            require(revealed_value(q, m, False) == draws(q, m), "after")
            require(revealed_value(q, m, True) == int(q > m), "before")
            reveal += 2
    after = as_pair(revealed_value(235, 224, False))
    before = as_pair(revealed_value(235, 224, True))
    require(after == as_pair(draws(235, 224)) and before == [1, 1], "large disclosure")
    comparison = dict(
        schema="tfcd.truth-cost.v1",
        protocol=sha(ROOT / "research/TRUTH_COST_PROTOCOL.md"),
        parent=sha(ROOT / "research/evidence/ballot-budget.json"),
        measured=measured(),
        two=scan(2),
        three=scan(3),
        single=[file(235, s) for s in range(4)],
        before=before,
        after=after,
        sealed=[11, 235],
        batch=batch(80, 235),
    )
    original = json.loads(report.read_bytes())
    for key, row in comparison.items():
        require(original[key] == row, "evidence " + key)
    require(original == comparison, "extra information")
    print(
        "Verified",
        games,
        "allocation games,",
        reveal + 2,
        "reveal-order games and",
        comparison["two"]["paths"] + comparison["three"]["paths"],
        "partial ledgers.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    verify(**vars(parser.parse_args()))
