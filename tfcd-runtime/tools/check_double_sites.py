"""Exhaust physical ballot positions in short streams with adaptive requests and delayed replies."""

from collections import Counter
from itertools import chain, combinations, product

from check_validity import require


def branch(size, cut, initial, base, faults, rule="last"):
    """Reference policy with a binary memory, optional consecutive failure threshold."""
    memory = initial
    failures = 0
    until = -1
    calls = []
    sent = []
    bad = []
    for t in range(size):
        if t in base or t <= until:
            calls.append(t)
        sent.append(memory)
        if memory != int(t < cut):
            bad.append(t)
        j = t - 4
        if j < 0 or j not in calls:
            continue
        truth = sent[j] == int(j < cut)
        left = truth ^ ((2 * j) in faults)
        right = truth ^ ((2 * j + 1) in faults)
        if left != right:
            continue
        if not left:
            until = t + 2
        if sent[j] != memory:
            continue
        if left:
            if rule == "streak":
                failures = 0
        else:
            failures += 1
            if rule == "last" or failures >= 2:
                memory = 1 - memory
                failures = 0
    return tuple(sent), tuple(calls), tuple(bad)


def mask_sets(size):
    physical = range(2 * size)
    return list(chain.from_iterable(combinations(physical, k) for k in range(3)))


def expected(size, cut, initial, base, rule):
    def run(*times):
        if len(times) == 2 and times[0] == times[1]:
            bits = (2 * times[0], 2 * times[0] + 1)
        else:
            bits = tuple(2 * t for t in times)
        return branch(size, cut, initial, base, bits, rule)

    nominal = run()
    out = {(): [1, nominal]}
    for j in nominal[1]:
        conflict = run(j)
        out[j,] = [2, conflict]
        out[j, j] = [1, run(j, j)]
        for k in conflict[1]:
            if k > j:
                out[j, k] = [4, run(j, k)]
    return out


def exhaustive(size=12, max_asks=3, rules=("last", "streak", "count")):
    masks = mask_sets(size)
    bases = [part for n in range(max_asks + 1) for part in combinations(range(size), n)]
    tally = Counter()
    for rule, cut, seed, base in product(rules, range(1, size), range(2), bases):
        tally["specs"] += 1
        counts = expected(size, cut, seed, base, rule)
        initial = counts[()][1][1]
        for flip in masks:
            path = branch(size, cut, seed, base, flip, rule)
            times = tuple(bit // 2 for bit in flip)
            if any(t not in path[1] for t in times):
                tally["unreachable"] += 1
                continue
            require(times in counts and path == counts[times][1], "omitted or merged branches")
            counts[times][0] -= 1
            if not times:
                tally["N"] += 1
            elif len(times) == 1:
                tally["S"] += 1
            elif times[0] == times[1]:
                tally["W"] += 1
            else:
                kind = "across" if times[0] < cut <= times[1] else "same"
                tally[kind] += 1
                if times[1] not in initial:
                    tally["new_" + kind] += 1
        require(all(row[0] == 0 for row in counts.values()), "mask multiplicity")
    return dict(tally)


if __name__ == "__main__":
    totals = exhaustive()
    require(
        totals
        == dict(
            specs=19734,
            N=19734,
            unreachable=5221257,
            S=154514,
            W=77257,
            same=298416,
            across=168756,
            new_same=72,
            new_across=700,
        ),
        "physical mask ledger",
    )
    print(totals, flush=True)
