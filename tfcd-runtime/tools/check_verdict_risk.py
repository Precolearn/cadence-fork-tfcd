"""Verify settled-result risk with a vote tree and forward accumulation of path mass."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from functools import lru_cache
from math import prod
from pathlib import Path

import numpy as np
from check_rotation import construct, deadlines
from check_single_fault import get_path, validate_times
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PROTOCOL = "a0aa8746b4bcfddddd861beb5b46a0974348809c9d4c77cb2605082a78d65686"
BASELINE = "12160f7534a8048248de217af6d46cee26112469fd08d00226c2ad76f3b6f9e3"
PREVIOUS = "85361ca9d2bb403fb6d408ca30ed898fca2d11f4b3c4cdbd6369da9d1be4c3dd"
RATES = [0, 10, 50, 100, 150, 200, 300, 500, 1000, 10000]
TESTS = [10**9, 10**10, 5 * 10**10]
OUT = 10**12
BASE = 10**18
W = 10**48


def tree(p, good, recent, adversarial):
    def explore(votes):
        if len(votes) == 1 and votes[0] and not recent:
            return Fraction(votes[0] != good)
        if len(votes) == 2 and votes[0] == votes[1]:
            return Fraction(votes[0] != good)
        if len(votes) == 3:
            return Fraction(votes[-1] != good)
        right = explore([*votes, good])
        wrong = explore([*votes, not good])
        same = right * (1 - p) + wrong * p
        return max(right, same) if adversarial else same

    return explore([])


@lru_cache(maxsize=16)
def probs(rate):
    p = Fraction(rate, 10**6)
    out = []
    for ok, r in ((True, False), (False, False), (True, True), (False, True)):
        exact = tree(p, ok, r, False)
        require(exact == tree(p, ok, r, True) and (BASE * exact).denominator == 1, "review tree")
        out.append(int(BASE * exact))
    require(out[2] == out[3], "recent history")
    return (*out[:3], int(BASE * p))


def record(a, q, frozen, truth, test, times, plan):
    right = a == truth
    sites, replies = validate_times(q, right, plan, 0)
    held = (frozen == test).sum(1)
    hit = deadlines(right, times) > 0
    lost = ~hit.all(1) | (held < held[0])
    # Concatenate checks, guarding against history spilling across row boundaries.
    row, col = np.nonzero(q)
    known = replies[row, col]
    recent = np.zeros(len(row), bool)
    for age in (1, 2, 3):
        recent[age:] |= (row[age:] == row[:-age]) & (~known[:-age])
    kind = (~right[row, col]).astype(int)
    kind[recent] = 2
    keep = (row > 0) & (col > sites[row - 1])
    ix = 3 * (row[keep] - 1) + kind[keep]
    n = len(sites)
    counts = np.bincount(ix, minlength=3 * n).reshape(n, 3)
    flags = kind[:n].tolist()
    witness = None
    for j, t in enumerate(sites, 1):
        if lost[j] and not lost[0]:
            witness = dict(
                time=int(t),
                category=flags[j - 1],
                correct=bool(right[0, t]),
                prior=hit[0].tolist(),
                observed=hit[j].tolist(),
                held=[int(held[0]), int(held[j])],
            )
            break
    return (tuple(flags), tuple(map(tuple, counts.tolist())), tuple(lost.tolist())), witness


@lru_cache(maxsize=65536)
def no_error(rate, counts):
    a, b, c, d = probs(rate)
    n = sum(counts)
    whole = BASE**n
    stable = (BASE - a) ** counts[0] * (BASE - b) ** counts[1] * (BASE - c) ** counts[2]
    return W * stable // whole, W * (BASE - d) ** n // whole


def forward(flags, counts, failed, rate):
    rates = probs(rate)
    common = rates[-1]
    reach = shared = W
    lower = upper = shared_low = shared_high = 0
    safe = 0 if failed[0] else W
    worst = W if failed[0] else 0
    forks = []
    for cat, parts, bad in zip(flags, counts, failed[1:], strict=True):
        p = rates[cat]
        rest, other = no_error(rate, parts)
        # First error is here. Put known mass into either the lower loss
        # sum or the lower survival sum. All other mass stays unresolved.
        if bad:
            lower += reach * p * rest
            shared_low += shared * common * other
            safe = (safe * (BASE - p) + BASE - 1) // BASE
        else:
            upper += reach * p * rest
            shared_high += shared * common * other
        reach = reach * (BASE - p) // BASE
        shared = shared * (BASE - common) // BASE
        forks.append((p, 0 if bad else rest))
    scale = W * BASE
    lo = lower // scale + (reach if failed[0] else 0)
    hi = W - upper // scale - (0 if failed[0] else reach)
    low = shared_low // scale + (shared if failed[0] else 0)
    high = W - shared_high // scale - (0 if failed[0] else shared)
    for p, rest in reversed(forks):
        after = (BASE - p) * worst + p * (W - rest)
        worst = max(worst, (after + BASE - 1) // BASE)
    return lo, hi, W - safe, worst, low, high


@lru_cache(maxsize=512)
def full(flags, counts, failed):
    return [forward(flags, counts, failed, p) for p in RATES]


def cohort(people):
    expected = []
    den = W ** len(people)
    for group in zip(*people, strict=True):
        row = []
        for j, values in enumerate(zip(*group, strict=True)):
            total = prod(W - c for c in values)
            whole, fraction = divmod(total * OUT, den)
            row.append(OUT - whole - int(bool(fraction) and not j % 2))
        expected.append(row)
    return expected


def summary(table):
    if not table:
        return None
    rows = []
    for k in range(len(RATES)):
        best = []
        for j in range(6):
            value, minus = max((row[k][j], -n) for n, row in table)
            best.append([value, *divmod(-minus, 8)])
        rows.append(best)
    cutoffs = []
    for col in (1, 3, 5):
        results = []
        for cap in TESTS:
            valid = [p for p, entry in zip(RATES, rows, strict=True) if entry[col][0] <= cap]
            results.append(valid[-1] if valid else None)
        cutoffs.append(results)
    return dict(rows=len(table), bounds=rows, highest_ppm=cutoffs)


def reconstruct(archive, base, key, rotation, ballot):
    trace = hashlib.sha256()
    scores = hashlib.sha256()
    all_rows = []
    example = None
    with gzip.open(archive, "rb") as f:
        for r in range(64):
            for s in range(8):
                cuts, plan, truth = construct(r, s, base)
                people = []
                for i in range(20):
                    head = get_path(f, trace)
                    group = [head] + [get_path(f, trace) for _ in range(int(head[1].sum()))]
                    a, q, kept = np.stack(group).transpose(1, 0, 2)
                    payload, w = record(a, q, kept, truth[i], base[(i + 10) % 20], cuts, plan)
                    if r in rotation["common"] and w is not None and example is None:
                        example = dict(row=r, shift=s, founder=i + 200, **w)
                    people.append(full(*payload))
                aggregate = cohort(people)
                for values in aggregate:
                    for x in values:
                        scores.update(x.to_bytes(8, "little"))
                n = r * 8 + s
                require(
                    aggregate[0] == [OUT * int(rotation["layouts"][key]["rows"][n][1] > 0)] * 6,
                    "zero-error risk",
                )
                all_rows.append((n, aggregate))
            print("Rebuilt verdict risk", key, r, flush=True)
        require(not f.read(1), "trailing bytes")
    require(trace.hexdigest() == rotation["layouts"][key]["trace"], "input digest")
    result = dict(
        aggregate=scores.hexdigest(),
        anchor=all_rows[0][1],
        example=example,
        all=summary(all_rows),
        equal=summary([(i, g) for i, g in all_rows if i // 64 == i // 8 % 8]),
        qualified=summary([(i, g) for i, g in all_rows if i // 8 in rotation["common"]]),
    )
    for kind in ("all", "equal", "qualified"):
        if result[kind] is None:
            continue
        ends = result[kind]["bounds"]
        old = ballot["layouts"][key][kind]["bounds"]
        for left, right in zip(ends, old, strict=True):
            for j in (0, 2):
                require(right[j][0] <= left[j][0] <= left[j + 1][0] <= right[j + 1][0], "nested bounds")
    return result


def verify(paths, source, previous, report):
    require(sha(ROOT / "research/VERDICT_RISK_PROTOCOL.md") == PROTOCOL, "design")
    require(sha(source) == BASELINE and sha(previous) == PREVIOUS, "reference")
    rotation = json.loads(source.read_bytes())
    ballot = json.loads(previous.read_bytes())
    expected = json.loads(report.read_bytes())
    _, x, _ = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    results = {}
    for key, path in zip(("native", "dual64"), paths, strict=True):
        results[key] = reconstruct(path, base, key, rotation, ballot)
        require(results[key] == expected["layouts"][key], "loss table " + key)
    fields = ["iid_lo", "iid_hi", "conditional_lo", "conditional_hi", "shared_lo", "shared_hi"]
    require(
        expected
        == dict(
            schema="tfcd.verdict-risk.v1",
            protocol=PROTOCOL,
            rotation=BASELINE,
            ballot=PREVIOUS,
            scale=OUT,
            limits=TESTS,
            rates_ppm=RATES,
            columns=fields,
            layouts=results,
        ),
        "evidence mismatch",
    )
    print("Verified 61,440 endpoints, contingent votes and shared-source contrast.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=2)
    cli.add_argument("rotation", type=Path)
    cli.add_argument("ballot", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    verify(args.paths, args.rotation, args.ballot, args.report)
