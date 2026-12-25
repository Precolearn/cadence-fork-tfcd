"""Independently count the effect of missing this check using only the published clock."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_review_window import GROUPS, PAIRED, inputs, paired_inputs
from check_single_fault import get_path, replay, validate_times
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PRESPEC = "530c483f89fe8cb85de0baf84f4368de260fe86149f51ec5c790ee72fb57e715"
PREVIOUS = {
    "review-window": "369e61ee95e0665face90f077ee28f006520831d6edccc850ca90d93ade01121",
    "gap-pair": "aae42869bad9ff6bfce0348fe66c925bcd976e3fc5c515ca6ee7cffea6d702ed",
}
NEW = (("random", 16), ("alternating", 64), ("crowded", 4))


def fresh(group, r, i, base):
    rng = np.random.default_rng([25122591, i])
    times = [t + int(rng.integers(41)) - 20 for t in (160, 300, 420, 560)]
    truth = base.copy()
    for t in times:
        truth[t:] = ~truth[t:]
    plan = np.zeros(680, bool)
    if group == "random":
        draw = np.random.default_rng([25122592, r, i])
        for start in range(0, 680, 8):
            plan[start + int(draw.integers(8))] = True
    elif group == "alternating":
        a, b = divmod(r, 8)
        plan[a::16] = True
        plan[8 + b :: 16] = True
    else:
        require(group == "crowded", "study name")
        for j in range(85):
            end = (j + r) % 4 in (2, 3)
            plan[8 * j + (7 if end else 0)] = True
    require(np.all(plan.reshape(85, 8).sum(1) == 1), "one in eight")
    return plan, times, truth


def schedule_after(plan):
    upcoming = [None] * len(plan)
    following = len(plan)
    for t in reversed(range(len(plan))):
        upcoming[t] = following
        if plan[t]:
            following = t
    return upcoming


def price(asked, verdicts, next_time):
    old = -1
    previous = []
    paid = 0
    for t in np.flatnonzero(asked):
        v = verdicts[t]
        paid += 1
        if not v or not all(previous[-3:]) or next_time[t] - old > 22:
            paid += 1
        old = int(t)
        previous.append(v)
    return paid


def classify(v, seen, span):
    early = not all(seen[-3:])
    wait = span > 22
    return [False, not v, not v or early, not v or wait, not v or early or wait, True]


def recount(plan, times, sites, right, asked, replies, kept):
    at_risk = []
    for s in times:
        win = np.lib.stride_tricks.sliding_window_view(right[:, s : s + 42], 20, axis=1)
        at_risk.append(win.sum(-1).max(1) > 18)
    hits = np.column_stack(at_risk)
    late = np.any(hits[0] & ~hits[1:], 1)
    due = schedule_after(plan)
    full = price(asked[0], replies[0], due)
    old = -1
    history = []
    counts = np.zeros((6, 5), int)
    fees = []
    leaked = []
    for j, t in enumerate(sites):
        v = right[0, t]
        guard = classify(v, history, due[t] - old)
        protected = classify(not v, history, due[t] - old)
        missed = late[j]
        harm = kept[j + 1] < kept[0]
        for idx in range(6):
            counts[idx, 0] += guard[idx]
            if not protected[idx] and (missed or harm):
                counts[idx, 1] += missed
                counts[idx, 2] += harm
                counts[idx, 3] += 1
                counts[idx, 4] += all(history)
                if idx == 4:
                    leaked.append(j + 1)
        if protected[4]:
            charge = full - (1 + int(guard[4])) + 3
        else:
            charge = price(asked[j + 1], replies[j + 1], due)
        fees.append(charge)
        old = int(t)
        history.append(v)
    require(full == len(sites) + counts[4, 0], "clean control")
    peak = max([full + int(full > len(sites)), *fees])
    return int(hits[0].sum()), counts, peak, fees, leaked


def verify(paths, report, workers):
    require(sha(ROOT / "research/SILENCE_PROTOCOL.md") == PRESPEC, "prespec")
    models, x, _ = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    old = {}
    for name, value in PREVIOUS.items():
        source = ROOT / f"research/evidence/{name}.json"
        require(sha(source) == value, "input stamp")
        old[name] = json.loads(source.read_bytes())
    studies = {}
    tests = [
        ("review-window", GROUPS, inputs),
        ("gap-pair", PAIRED, paired_inputs),
        ("silence", NEW, fresh),
    ]
    submitted = json.loads(report.read_bytes())
    replays = paths_seen = 0
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=workers) as pool:
        lib = compile_variant(Path(tmp), "native")
        for (name, groups, make), ledger in zip(tests, paths, strict=True):
            counts = {}
            trace = hashlib.sha256()
            cost = hashlib.sha256()
            with gzip.open(ledger, "rb") as f:
                for g, size in groups:
                    rows = []
                    for r in range(size):
                        tasks = []
                        qn = hits = 0
                        values = np.zeros((6, 5), int)
                        peak = []
                        for i in range(20):
                            if name == "gap-pair":
                                plan, times, y = make(g, r, base[i])
                            else:
                                plan, times, y = make(g, r, i, base[i])
                            head = get_path(f, trace)
                            bunch = [head] + [get_path(f, trace) for _ in range(int(head[1].sum()))]
                            paths_seen += len(bunch)
                            a, q, stored = np.stack(bunch).transpose(1, 0, 2)
                            right = a == y
                            sites, reports = validate_times(q, right, plan, 0)
                            other = (i + 10) % 20
                            held = (stored == base[other]).sum(1)
                            h, table, worst, fees, misses = recount(
                                plan, times, sites, right, q, reports, held
                            )
                            cost.update(b"".join(int(k).to_bytes(2, "little") for k in fees))
                            peak.append(worst)
                            values += table
                            qn += len(sites)
                            hits += h
                            check = set(misses)
                            if name == "silence":
                                check.update((0, 1))
                            for k in sorted(check):
                                if k in misses:
                                    print(
                                        "Miss",
                                        name,
                                        g,
                                        r,
                                        i + 200,
                                        sites[k - 1],
                                        held[0],
                                        held[k],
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
                                    reports[k],
                                    right[k],
                                    stored[k],
                                )
                                tasks.append(pool.submit(replay, job))
                        replays += sum(j.result() for j in tasks)
                        passed = [
                            hits == 80 and not losses and extra <= qn // 4
                            for extra, _, _, losses, _ in values.tolist()
                        ]
                        row = dict(
                            sites=qn, timely=hits, table=values.tolist(), peaks=peak, passed=passed
                        )
                        if name in old:
                            ref = old[name]["groups"][g][r]
                            require(ref["counts"][:2] == [qn, hits], "known scores")
                            for idx, j in [(0, 0), (1, 1), (2, 4), (5, 8)]:
                                require(row["table"][idx][:4] == ref["rules"][j][:4], "known comparison")
                        require(submitted["studies"][name]["groups"][g][r] == row, f"{name} {g} {r}")
                        rows.append(row)
                        print("Recounted", g, r, flush=True)
                    counts[g] = rows
                require(f.read(1) == b"", "tail")
            if name in old:
                require(trace.hexdigest() == old[name]["trace"], "old bytes")
            studies[name] = dict(groups=counts, trace=trace.hexdigest(), costs=cost.hexdigest())
    expected = dict(
        schema="tfcd.silence.v1",
        protocol=PRESPEC,
        parents=PREVIOUS,
        columns=["extra", "late", "hold", "either", "no_past"],
        rules=["none", "negative", "recent", "spacing", "both", "always"],
        studies=studies,
    )
    require(expected == submitted, "exact summary")
    print("Verified", paths_seen, "paths,", replays, "independent replays.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledgers", nargs=3, type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    opts = cli.parse_args()
    verify(opts.ledgers, opts.report, opts.workers)
