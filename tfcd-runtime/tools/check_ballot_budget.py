"""Rebuild all eligible placements using explicit ballot masks and billing on affected paths."""

import argparse
import gzip
import hashlib
import json
from itertools import combinations, pairwise, product
from math import comb
from pathlib import Path

import numpy as np
from check_issued_outcome import WIDTH, check_ledger, table
from check_single_fault import first_hit
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture


def read_triple(bits, split):
    if bits[0] == bits[1] == bits[2]:
        return bits[0]
    if not split:
        return None
    return sorted(bits)[1]


def rules():
    report = {}
    for key, n in (("two", 2), ("majority", 3), ("drop", 3), ("first", 3), ("four", 4), ("five", 5)):
        bad = twice = total = 0
        # By bit symmetry it suffices to start at 00. Both truths are varied separately below.
        for a, b in product(range(3), repeat=2):
            if a + b > 2:
                continue
            mult = 4 * comb(n, a) * comb(n, b)
            total += mult
            if key == "first":
                require(not (a >= 3 or b >= 3 or (a > 0 and b >= 2)), "budget")
            elif key in ("two", "drop"):
                bad += mult * int(a == n or b == n)
                twice += mult * int(0 < a < n and 0 < b < n)
            else:
                bad += mult * int(2 * max(a, b) > n)
                twice += mult * int(2 * a == 2 * b == n)
        report[key] = dict(width=n, checked=total, false=bad, twice=twice)
    return report


def direct_triple(size):
    """Bit-mask of all truths at once. Check every physical pair for every length."""
    count = 0
    for n in range(1, size + 1):
        truths = np.arange(1 << n)[:, None] >> np.arange(n) & 1
        for cost in range(3):
            for bits in combinations(range(n * 3), cost):
                votes = np.repeat(truths, 3, axis=1)
                if bits:
                    votes[:, bits] ^= 1
                reps = votes.reshape(len(votes), n, 3)
                for j, sent in enumerate(reps[0]):
                    value = read_triple(sent, bool(bits and bits[0] // 3 < j))
                    if value is None:
                        require(bits[0] // 3 == j, "wrong first split")
                    else:
                        require(value == 0, "wrong majority")
                majority = reps.sum(2) >= 2
                split = (reps[:, :, 1:] != reps[:, :, :1]).any(2)
                erased = split & (split.cumsum(1) == 1)
                require(
                    not ((majority != truths) & ~erased).any() and (erased.sum(1) <= min(cost, 1)).all(),
                    "truth table",
                )
                count += len(votes)
    return count


def from_masks(ask):
    # Each physical vote can be the first error. Create one row per possible
    # second vote and resolve the two damaged replies in arrival order.
    sites = np.flatnonzero(ask[0])
    idx, p = np.nonzero(ask[1:] & (np.arange(680) > sites[:, None]))
    first = sites[idx]
    # All 3x3 combinations are distinct even for a repeated dynamic input.
    left, right = np.indices((3, 3)).reshape(2, 9)
    rows = 0
    weights = np.full(len(sites), 6)
    arrivals = 0
    overdue = 0
    new = 0
    pending = 0
    for a, b in zip(left, right, strict=True):
        for value in (0, 1):
            first_ballots = [value ^ int(side == a) for side in range(3)]
            second_ballots = [value ^ int(side == b) for side in range(3)]
            require(
                read_triple(first_ballots, False) is None and read_triple(second_ballots, True) == value,
                "physical slots",
            )
        rows += len(p)
        weights += np.bincount(idx, minlength=len(sites))
        arrivals += np.count_nonzero(first < 676)
        overdue += np.count_nonzero(p >= 676)
        new += np.count_nonzero(~ask[0, p])
        pending += np.count_nonzero(p - first <= 4)
    isolated = 0
    for value in (0, 1):
        for count in (1, 2):
            for slots in combinations(range(3), count):
                require(
                    read_triple([value ^ int(k in slots) for k in range(3)], False) is None, "isolated"
                )
                if not value:
                    isolated += len(sites)
    costs = (np.count_nonzero(ask, axis=1) * 3).tolist()
    arrivals += 6 * np.count_nonzero(sites < 676)
    overdue += 6 * np.count_nonzero(sites >= 676)
    stream = hashlib.sha256()
    billed = 0
    for weight, price in zip([1, *weights.tolist()], costs, strict=True):
        billed += weight * price
        stream.update(weight.to_bytes(8, "little") + price.to_bytes(8, "little"))
    return dict(
        none=1,
        one=isolated // 2,
        both=isolated // 2,
        different=rows,
        masks=1 + isolated + rows,
        drop=arrivals,
        new=new,
        inflight=pending,
        last_unseen=overdue,
        peak=max(costs),
        billed=billed,
        clean=costs[0],
        tail=3 * np.count_nonzero(sites >= 676),
        by_first=stream.hexdigest(),
    )


def dynamic_slots(sites):
    """Min bill among all no-fault schedules with a gap of at least five steps."""
    starts = [0]
    low = []
    for i, t in enumerate(sites):
        back = int(np.searchsorted(sites, t - 4))
        starts.append(max(starts[i], 1 + starts[back]))
        if starts[-1] > starts[i]:
            low.append(int(t))
    require(all(b - a >= 5 for a, b in pairwise(low)), "overlap")
    return low


def constrained(asks, spaced):
    sites = np.flatnonzero(asks[0])
    cheap = sites if spaced else dynamic_slots(sites)
    slot = np.zeros(680, bool)
    slot[cheap] = True
    local = 3 - slot[sites].astype(int)
    up_to = slot.cumsum()[np.minimum(sites + 4, 679)]
    row = np.arange(1, len(asks)) * slot[sites]
    count = asks.sum(1)
    clean = 3 * int(count[0]) - len(cheap)
    price = count[row] * 3 - up_to
    start, k = np.nonzero(asks[row] & (np.arange(680) >= sites[:, None] + (5 if spaced else 1)))
    j = sites[start]
    before = k - j <= 4
    second_short = slot[k] & before
    require(not (second_short & slot[j]).any(), "two discards")
    drop_index = np.where(second_short, np.searchsorted(sites, k) + 1, row[start])
    price_pairs = count[drop_index] * 3 - up_to[start]
    multiplicity = local[start] * (3 - second_short)
    pairs = int(multiplicity.sum())
    dropped = int(
        local[slot[sites] & (sites < 676)].sum()
        + multiplicity[(slot[j] & (j < 676)) | (second_short & (k < 676))].sum()
    )
    return dict(
        clean=clean,
        cheap=len(cheap),
        one=clean,
        different=pairs,
        masks=1 + clean + pairs,
        drop=dropped,
        new=int(multiplicity[~asks[0, k]].sum()),
        inflight=int(multiplicity[before].sum()),
        peak=max(clean, int(price.max()), int(price_pairs.max(initial=0))),
        billed=clean + int(local @ price) + int(multiplicity @ price_pairs),
    )


def identities(ask):
    places = np.flatnonzero(ask[0]).tolist()
    memberships = [0b0011, 0b1100, 0b0101, 0b1010, 0b1001]
    invoices = [2 * len(places)]
    pending = 0
    for k, when in enumerate(places):
        nominal = ask[0]
        changed = ask[k + 1]
        require(not (changed[: when + 5] ^ nominal[: when + 5]).any(), "paid early")
        price = 0
        suspect = memberships[k % 5]
        for i, t in enumerate(np.flatnonzero(changed)):
            if when < t <= when + 4:
                require(memberships[i % 5] & ~suspect, "unsafe source")
                pending += 1
            price += 1 + int(t < when + 5)
        invoices.append(price)
    return dict(
        clean=invoices[0],
        first=len(places),
        received=len([j for j in places if j < 676]),
        inflight=pending,
        peak=max(invoices),
        least=min(invoices),
        sum_first=sum(invoices[1:]),
        by_first=hashlib.sha256(b"".join(k.to_bytes(4, "little") for k in invoices)).hexdigest(),
    )


def solve_pairs(n):
    # Worlds with the same visible votes must give the same answer except for at
    # most one fixed address. With a single liar, that address is the first split.
    pairs = list(combinations(range(n), 2))
    good = cases = 0
    for suffix in product(pairs, repeat=4):
        roster = [(0, 1), *suffix]
        if len(set(roster)) < 5:
            first, second = next((i, j) for i, j in combinations(range(5), 2) if roster[i] == roster[j])
            # Each of the two could be the liar on both questions. The transcript
            # is identical but both scores must be reversed. No other reply helps.
            u, v = roster[first]
            conflicts = (1 << first) | (1 << second)

            def replies(liar, true, roster=roster, conflicts=conflicts):
                return [
                    [((true >> i) & 1) ^ int(p == liar and (conflicts >> i) & 1) for p in pair]
                    for i, pair in enumerate(roster)
                ]

            require(replies(u, 0) == replies(v, conflicts), "identical votes")
            continue
        good += 1
        for liar in range(n):
            exposure = sum(1 << i for i, pair in enumerate(roster) if liar in pair)
            for lies in range(32):
                if lies & ~exposure:
                    continue
                for truth in range(32):
                    suspects = ()
                    for i, pair in enumerate(roster):
                        real = (truth >> i) & 1
                        left, right = (real ^ int(who == liar and (lies >> i) & 1) for who in pair)
                        if left != right and not suspects:
                            suspects = pair
                            continue
                        answer = left if pair[0] not in suspects else right
                        require(answer == real, "named ballot")
                    cases += 1
    return dict(total=len(pairs) ** 4, feasible=good), cases


def check_group(archive, counter, n, truth, target):
    nrows = counter[0] + 1
    part = archive.read(WIDTH * nrows)
    require(len(part) == WIDTH * nrows, "tape")
    paths = table(part)
    skip = (sum(counter[1:]) + 4) * WIDTH
    require(len(archive.read(skip)) == skip, "other arms")
    phase, i = divmod(n, 20)
    check_ledger(paths, truth, phase, i, "matched")
    correct = paths[:, 0] == truth
    delay = first_hit(correct)
    require(delay.min() >= 20 and delay.max() <= 42, "recovery")
    for j, a in enumerate((160, 300, 420, 560)):
        segment = correct[:, a : a + 62]
        for t in range(20, 63):
            require(((delay[:, j] > t) | (segment[:, t - 20 : t].sum(1) >= 19)).all(), "sustained")
    retention = 680 - (paths[:, 2] != target).sum(1)
    require(retention.min() == retention[0], "retention")
    record = dict(
        cases=nrows, slowest=int(delay.max()), baseline=int(retention[0]), least=int(retention.min())
    )
    q = paths[:, 1]
    return dict(
        founder=200 + i,
        phase=phase,
        checked=record,
        first=from_masks(q),
        mixed=constrained(q, False),
        spaced=constrained(q, True),
        named=identities(q),
    )


def verify(archive, report):
    source = ROOT / "research/evidence/issued-outcome.json"
    saved = json.loads(report.read_bytes())
    meta = json.loads(source.read_bytes())["inputs"]
    require(sha(archive) == meta["archive"], "saved evidence")
    _, x, y = fixture()
    held = x[:, :, 1] > x[:, :, 0]
    panels = []
    with gzip.open(archive, "rb") as block:
        for n in range(80):
            row = check_group(block, meta["counts"][n], n, y[n % 20], held[(n + 10) % 20])
            require(row == saved["panels"][n], "placements " + str(n))
            panels.append(row)
    tests = direct_triple(6)
    rotations = {}
    named = 0
    for n in (3, 4):
        rotations[str(n)], size = solve_pairs(n)
        named += size
    require(
        saved
        == dict(
            schema="tfcd.ballot-budget.v1",
            protocol=sha(ROOT / "research/BALLOT_BUDGET_PROTOCOL.md"),
            parent=sha(source),
            archive=sha(archive),
            rules=rules(),
            rotations=rotations,
            panels=panels,
        ),
        "profiles",
    )
    print(
        "Verified",
        sum(x["first"]["masks"] for x in panels),
        "physical placements,",
        tests,
        "short triples and",
        named,
        "named-source cases.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("report", type=Path)
    verify(**vars(cli.parse_args()))
