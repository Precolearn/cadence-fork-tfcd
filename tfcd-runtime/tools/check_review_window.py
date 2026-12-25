"""Reconstruct all one-error paths, check history costs and replay new and harmful paths."""

import argparse
import gzip
import hashlib
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_single_fault import base_mask, get_path, replay, validate_times
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PROTOCOL = "139043a1047aaf62b1a0c0df8451fb4c06d96f6f898a4c8ce8faaf304cc5eaac"
PREVIOUS = "d973a718805acd4af469ddad51ff07a2e9ea2d45e7c44381499f8e4ab3b6af55"
ORIGINAL = "be5837078e3d2e861bc468cf73a29821c4b9089ec8517bc967b3562f351299c9"
GROUPS = (("existing", 21), ("fresh", 10), ("shifted", 10), ("phase", 8), ("gaps", 2))
METHODS = ["none", "0", "1", "2", "3", "4", "8", "16", "all"]


def inputs(name, rep, i, initial):
    planned = np.zeros(680, bool)
    if name == "existing":
        planned = base_mask(rep, i, 0)
    elif name in {"shifted", "fresh"}:
        sampler = np.random.default_rng([25122571, rep, i])
        for start in range(0, 680, 8):
            planned[start + sampler.integers(8)] = True
    elif name == "phase":
        planned[rep::8] = True
    elif name == "gaps":
        for b in range(85):
            planned[b * 8 + (7 if b % 2 != rep else 0)] = True
    else:
        raise ValueError(name)
    require((planned.reshape(85, 8).sum(1) == 1).all(), "missing audit")
    times = [160, 300, 420, 560]
    if name == "shifted":
        shift = np.random.default_rng([25122572, rep, i])
        times = [t + int(shift.integers(41)) - 20 for t in times]
    a, b, c, d = times
    truth = initial.copy()
    truth[a:b] ^= True
    truth[c:d] ^= True
    return planned, times, truth


def bill(verdicts):
    # Each failure covers this query and at most the next three.
    n = len(verdicts)
    paid = set()
    for j in np.flatnonzero(~verdicts):
        paid.update(range(j, min(n, j + 4)))
    return n + len(paid)


def needs(method, first, earlier):
    if method == "none":
        return False
    if method == "all":
        return True
    size = int(method)
    return not first or (size > 0 and not all(earlier[-size:]))


def score(right, kept, asked, observed, sites, times):
    good = []
    for start in times:
        scores = np.lib.stride_tricks.sliding_window_view(right[:, start : start + 42], 20, axis=1).sum(
            -1
        )
        good.append(scores.max(1) >= 19)
    good = np.stack(good, axis=1)
    lost = (~good[1:]) & good[0]
    dropped = kept[1:] < kept[0]
    clean = right[0, sites]
    total = bill(clean)
    cost = []
    measures = np.zeros((len(METHODS), 5), int)
    affected = [set() for _ in METHODS]
    positions = []
    false_claim = absent = greatest = 0
    for j, verdict in enumerate(clean):
        prior = clean[:j]
        late = bool(lost[j].any())
        damage = late or dropped[j]
        if damage and not verdict:
            false_claim += 1
            if prior.all():
                absent += 1
            else:
                greatest = max(greatest, j - int(np.flatnonzero(~prior)[-1]))
        for k, m in enumerate(METHODS):
            if needs(m, verdict, prior):
                measures[k, 0] += 1
            if damage and not needs(m, not verdict, prior):
                measures[k, 1] += late
                measures[k, 2] += dropped[j]
                measures[k, 3] += 1
                affected[k].update(np.flatnonzero(lost[j]))
                if m == "3":
                    positions.append(j + 1)
        if needs("3", not verdict, prior):
            charge = total - (2 if needs("3", verdict, prior) else 1) + 3
        else:
            charge = bill(observed[j + 1, asked[j + 1]])
        cost.append(charge)
    require(total == len(sites) + measures[4, 0], "clean count")
    for k, indices in enumerate(affected):
        measures[k, 4] = len(indices)
    peak = max([total + int(total > len(sites)), *cost])
    counts = [len(sites), int(good[0].sum()), false_claim, absent, greatest, peak]
    return counts, measures, cost, positions


LIMIT = "6adf1bc5c8dd3296583c3367edcf5f0346638f10c14bed7fe5d0fb24cfe68e52"
BASELINE = "369e61ee95e0665face90f077ee28f006520831d6edccc850ca90d93ade01121"
PAIRED = (("pair", 64), ("fixed", 8))


def paired_inputs(name, rep, initial):
    cuts = [b * 8 + 1 for b in (20, 37, 52, 70)]
    truth = initial.copy()
    queries = np.zeros(680, bool)
    for s in cuts:
        truth[s:] ^= True
    for start in range(0, 680, 8):
        if name == "fixed":
            pos = rep
        elif start - 7 in cuts:
            pos = rep // 8
        elif start - 15 in cuts:
            pos = rep % 8
        else:
            pos = 0
        queries[start + pos] = True
    require(int(queries.sum()) == 85, "planned checks")
    return queries, cuts, truth


def reconstruct(i, sites, k, plan, right, times, kept):
    t = int(sites[k - 1])
    previous = next((p for p in range(t - 1, -1, -1) if plan[p]), None)
    following = next((p for p in range(t + 1, 680) if plan[p]), None)
    lag = next((j for j, p in enumerate(reversed(sites[: k - 1]), 1) if not right[0, p]), None)

    def when(branch):
        return [
            next((m for m in range(20, 43) if sum(right[branch, s + m - 20 : s + m].tolist()) >= 19), 0)
            for s in times
        ]

    return dict(
        at=t,
        founder=i + 200,
        lag=lag,
        previous=previous,
        following=following,
        reference=when(0),
        fault=when(k),
        held=[int(kept[0]), int(kept[k])],
    )


def verify(ledger, report, workers, paired=False):
    if paired:
        require(
            sha(ROOT / "research/GAP_PAIR_PROTOCOL.md") == LIMIT
            and sha(ROOT / "research/evidence/review-window.json") == BASELINE,
            "paired study",
        )
    require(
        sha(ROOT / "research/REVIEW_WINDOW_PROTOCOL.md") == PROTOCOL
        and sha(ROOT / "research/evidence/second-vote.json") == PREVIOUS,
        "study inputs",
    )
    submitted = json.loads(report.read_bytes())
    tape = hashlib.sha256()
    pay = hashlib.sha256()
    models, x, labels = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    passed = True
    groups = {}
    replays = paths = 0
    with (
        TemporaryDirectory() as tmp,
        gzip.open(ledger, "rb") as src,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = compile_variant(Path(tmp), "native")
        first_row = None
        for name, n in PAIRED if paired else GROUPS:
            rows = []
            for r in range(n):
                totals = np.zeros(6, int)
                methods = np.zeros((9, 5), int)
                peaks = []
                jobs = []
                misses = []
                stamp = hashlib.sha256()
                for i in range(20):
                    plan, times, y = (
                        paired_inputs(name, r, base[i]) if paired else inputs(name, r, i, base[i])
                    )
                    if not paired and name != "shifted":
                        require(np.array_equal(y, labels[i]), "reference")
                    head = get_path(src, tape)
                    branches = [get_path(src, tape) for _ in range(int(head[1].sum()))]
                    a, q, read = np.stack([head, *branches]).transpose(1, 0, 2)
                    if paired and r == 0:
                        for bits in [a, q, read]:
                            stamp.update(bits.tobytes())
                    paths += len(a)
                    right = a == y
                    sites, observed = validate_times(q, right, plan, 0)
                    other = (i + 10) % 20
                    kept = (read == base[other]).sum(1)
                    counts, measures, cost, leaks = score(right, kept, q, observed, sites, times)
                    pay.update(struct.pack(f"<{len(cost)}H", *cost))
                    totals[:4] += counts[:4]
                    totals[4:] = np.maximum(totals[4:], counts[4:])
                    peaks.append(counts[5])
                    methods += measures
                    selected = set(leaks)
                    if name != "existing":
                        selected.update([0, len(sites) // 2 + 1])
                    for k in sorted(selected):
                        if k in leaks:
                            misses.append(reconstruct(i, sites, k, plan, right, times, kept))
                            print(
                                "Unprotected",
                                name,
                                r,
                                i + 200,
                                "at",
                                sites[k - 1],
                                "held",
                                kept[0],
                                kept[k],
                                flush=True,
                            )
                        job = (
                            lib,
                            models[i],
                            x[i],
                            x[other],
                            0,
                            a[k],
                            q[k],
                            observed[k],
                            right[k],
                            read[k],
                        )
                        jobs.append(pool.submit(replay, job))
                replays += sum(f.result() for f in jobs)
                ok = bool(totals[1] == 80 and not methods[4, 3] and methods[4, 0] <= totals[0] // 4)
                passed &= ok
                row = dict(counts=totals.tolist(), rules=methods.tolist(), peaks=peaks, passed=ok)
                if paired:
                    row["losses"] = misses
                    if r == 0:
                        if first_row is not None:
                            require(stamp.digest() == first_row, "repeated phase zero")
                        first_row = stamp.digest()
                require(row == submitted["groups"][name][r], f"{name} {r}")
                rows.append(row)
                print("Confirmed", name, r, flush=True)
            if name == "existing":
                require(tape.hexdigest() == ORIGINAL, "archived branches")
            groups[name] = rows
        require(not src.read(1), "extra path")
    expected = dict(
        schema="tfcd.gap-pair.v1" if paired else "tfcd.review-window.v1",
        protocol=LIMIT if paired else PROTOCOL,
        parent=BASELINE if paired else PREVIOUS,
        trace=tape.hexdigest(),
        costs=pay.hexdigest(),
        columns=["extra", "late", "hold", "either", "at_risk"],
        rules=METHODS,
        counts=["sites", "clean_cuts", "false_success_damage", "no_history", "largest_lag", "peak"],
        groups=groups,
        passed=passed,
    )
    require(submitted == expected, "reconstructed evidence")
    print("Checked", paths, "paths and", replays, "native replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--paired", action="store_true", help="check the two-gap challenge")
    args = parser.parse_args()
    verify(args.ledger, args.report, args.workers, args.paired)
