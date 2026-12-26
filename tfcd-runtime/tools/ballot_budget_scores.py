"""Measure paid ballots under three explicit limits on the source of wrong reports."""

import argparse
import gzip
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from issued_outcome_scores import BYTES, ROOT, split_bits
from single_fault_scores import recoveries

from tfcd.artifacts import digest, fixture

PLAN = "83bda13283bd617e26a30296026c435b5702f08c1323b6f6cbf297c27bdbf431"
PARENT = "343262ff721d035f66321664af9d5f264ce028e6dfe56106e8eba2c3245de9a4"
SCHEDULE = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3))
DOCUMENT = ROOT / "research/BALLOT_BUDGET_PROTOCOL.md"
SOURCE = ROOT / "research/evidence/issued-outcome.json"


def decode(mode, votes, spent=False):
    """Only the first disagreement in first mode may be suppressed."""
    ones = sum(votes)
    mixed = 0 < ones < len(votes)
    if mixed and (mode == "drop" or (mode == "first" and not spent)):
        return None
    if ones * 2 == len(votes):
        return None
    return int(ones * 2 > len(votes))


def all_rules():
    result = {}
    for name, width, mode in [
        ("two", 2, "drop"),
        ("majority", 3, "majority"),
        ("drop", 3, "drop"),
        ("first", 3, "first"),
        ("four", 4, "majority"),
        ("five", 5, "majority"),
    ]:
        checked = incorrect = discarded = 0
        for truth in product((0, 1), repeat=2):
            for faults in range(3):
                for wrong in combinations(range(2 * width), faults):
                    checked += 1
                    lost = 0
                    bad = False
                    for j, true in enumerate(truth):
                        votes = [true ^ int((j * width + b) in wrong) for b in range(width)]
                        choice = decode(mode, votes, bool(lost))
                        lost += int(choice is None)
                        bad |= choice is not None and true != choice
                    incorrect += int(bad)
                    discarded += int(lost > 1)
                    demand(faults > 0 or not lost, "unforced erasure")
        result[name] = dict(width=width, checked=checked, false=incorrect, twice=discarded)
    return result


def rotation(people, ticks=5):
    pairs = list(combinations(range(people), 2))
    feasible = 0
    for rest in product(pairs, repeat=ticks - 1):
        proposed = (pairs[0], *rest)
        if all(set(proposed[k]) - set(proposed[j]) for j, k in combinations(range(ticks), 2)):
            feasible += 1
    return dict(total=len(pairs) ** (ticks - 1), feasible=feasible)


def best_two(sites):
    """The earliest available double slot leaves the largest possible suffix."""
    chosen = []
    for j in sites:
        if not chosen or j >= chosen[-1] + 5:
            chosen.append(j)
    return chosen


def check_trajectory(logs, i, phase, y, target):
    sites = np.flatnonzero(logs[0, 1])
    split_bits(logs, np.r_[-1, sites], phase, i, y, "matched")
    hit = logs[:, 0] == y
    delays = recoveries(hit)
    demand(((delays >= 20) & (delays <= 42)).all(), "late")
    for col, start in enumerate((160, 300, 420, 560)):
        last = hit[:, start : start + 62].cumsum(1, dtype=np.int16)
        rate = last[:, 19:].copy()
        rate[:, 1:] -= last[:, :-20]
        demand(not np.any((rate < 19) & (np.arange(20, 63) >= delays[:, col, None])), "lost again")
    hold = (logs[:, 2] == target).sum(1)
    demand((hold >= hold[0]).all(), "retention")
    return dict(cases=len(logs), slowest=int(delays.max()), baseline=int(hold[0]), least=int(hold.min()))


def triple(asks):
    # Leftmost faulty issue j. Six local masks (one of three, or two of three).
    # The other nine masks apply only to later questions on that particular S.
    sites = np.flatnonzero(asks[0])
    after = asks[1:] & (np.arange(680) > sites[:, None])
    count = after.sum(1)
    extra = after & ~asks[0]
    early = np.arange(680) <= sites[:, None] + 4
    demand(not (extra & early).any(), "queried before observation")
    multiplicity = np.r_[1, 6 + 9 * count]
    fares = 3 * asks.sum(1)
    return dict(
        none=1,
        one=len(sites) * 3,
        both=len(sites) * 3,
        different=int(count.sum()) * 9,
        masks=int(multiplicity.sum()),
        drop=int(multiplicity[1:][sites < 676].sum()),
        new=int(extra.sum()) * 9,
        inflight=int((early & after).sum()) * 9,
        last_unseen=int(9 * after[:, 676:].sum() + 6 * (sites >= 676).sum()),
        peak=int(fares.max()),
        billed=int(fares @ multiplicity),
        clean=int(fares[0]),
        tail=3 * int(asks[0, 676:].sum()),
        by_first=hashlib.sha256(
            np.column_stack((multiplicity, fares)).astype("<i8").tobytes()
        ).hexdigest(),
    )


def mixed(asks, spaced):
    sites = np.flatnonzero(asks[0]).tolist()
    cheap = set(sites if spaced else best_two(sites))
    widths = {j: 2 if j in cheap else 3 for j in sites}
    clean = sum(widths.values())
    single = sum(widths.values())
    paid = peak = clean
    cross = erases = added = early = 0
    index = {j: i for i, j in enumerate(sites, 1)}
    counts = asks.sum(1).tolist()
    # For a split on a three-voter item the emitted actions still match N.
    for j in sites:
        h = widths[j]
        drop = h == 2
        row = index[j] if drop else 0
        saved = sum(t <= j + 4 for t in cheap)
        fare = 3 * counts[row] - saved
        paid += h * fare
        peak = max(peak, fare)
        erases += h * int(drop and j < 676)
        for k in np.flatnonzero(asks[row]).tolist():
            if k <= j or (spaced and k < j + 5):
                continue
            width = widths[k] if k <= j + 4 else 3
            demand(not (width == 2 and drop), "two erasures")
            weight = width * h
            cross += weight
            early += weight * int(k <= j + 4)
            added += weight * int(k not in index)
            erases += weight * int((drop and j < 676) or (width == 2 and k < 676))
            price = 3 * counts[index[k]] - saved if width == 2 else fare
            paid += price * weight
            peak = max(peak, price)
    return dict(
        clean=clean,
        cheap=len(cheap),
        one=single,
        different=cross,
        masks=1 + single + cross,
        drop=erases,
        new=added,
        inflight=early,
        peak=peak,
        billed=paid,
    )


def named(asks):
    sites = np.flatnonzero(asks[0]).tolist()
    fares = [2 * len(sites)]
    pending = 0
    for start, j in enumerate(sites):
        suspects = set(SCHEDULE[start % 5])
        heard = set(range(4)) - suspects
        demand(len(heard) == 2, "sources outside first split")
        on_route = [i for i in range(start + 1, len(sites)) if sites[i] <= j + 4]
        for i in on_route:
            demand(bool(set(SCHEDULE[i % 5]) & heard), "source reused in flight")
        pending += len(on_route)
        sent = start + 1 + len(on_route)
        later = int(asks[start + 1, j + 5 :].sum())
        demand(sent + later == int(asks[start + 1].sum()), "first split prefix")
        fares.append(2 * sent + later)
    return dict(
        clean=fares[0],
        first=len(sites),
        received=sum(j < 676 for j in sites),
        inflight=pending,
        peak=max(fares),
        least=min(fares),
        sum_first=sum(fares[1:]),
        by_first=hashlib.sha256(np.array(fares, "<i4").tobytes()).hexdigest(),
    )


def panel(asks):
    return dict(first=triple(asks), mixed=mixed(asks, False), spaced=mixed(asks, True), named=named(asks))


def study(archive):
    demand(digest(SOURCE) == PARENT and digest(DOCUMENT) == PLAN, "plan")
    inputs = json.loads(SOURCE.read_bytes())["inputs"]
    demand(digest(archive) == inputs["archive"], "archive")
    _, x, y = fixture()
    result = []
    with gzip.open(archive, "rb") as stream:
        for idx in range(80):
            phase, i = divmod(idx, 20)
            lengths = inputs["counts"][idx]
            body = stream.read(BYTES * (lengths[0] + 1))
            demand(len(body) == BYTES * (lengths[0] + 1), "records")
            rest = BYTES * (4 + sum(lengths[1:]))
            demand(len(stream.read(rest)) == rest, "other arms")
            paths = (
                np.unpackbits(np.frombuffer(body, "u1"), bitorder="little").reshape(-1, 7, 680).view(bool)
            )
            held = x[(i + 10) % 20]
            summary = check_trajectory(paths, i, phase, y[i], held[:, 1] > held[:, 0])
            result.append(dict(founder=200 + i, phase=phase, checked=summary, **panel(paths[:, 1])))
            if i == 19:
                print("Phase", phase, "verified.", flush=True)
    return dict(
        schema="tfcd.ballot-budget.v1",
        protocol=PLAN,
        parent=PARENT,
        archive=digest(archive),
        rules=all_rules(),
        rotations={str(n): rotation(n) for n in (3, 4)},
        panels=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "report")
    save(args.output, study(args.archive))
