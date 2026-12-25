"""Charge a second ballot when an unchecked false success could cost 23 steps."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand
from review_window_eval import (
    GROUPS,
    PAIRS,
    ROOT,
    history,
    offset_plan,
    settings,
    timely,
)
from silence_eval import FRESH, PLAN, challenge
from single_fault_scores import read_family

from tfcd.artifacts import digest, fixture, write

STUDIES = {"review-window": GROUPS, "gap-pair": PAIRS, "silence": FRESH}
RULES = ["none", "negative", "recent", "spacing", "both", "always"]


def next_planned(plan):
    # Ignore extra requests that may become due only after this reply.
    schedule = np.r_[np.flatnonzero(plan), 680]
    return schedule[np.searchsorted(schedule, np.arange(680), side="right")]


def guards(verdict, age, far):
    always = np.ones(len(verdict), bool)
    recent = age <= 3
    return np.stack(
        [~always, ~verdict, ~verdict | recent, ~verdict | far, ~verdict | recent | far, always]
    )


def bills(query, correct, sites, due, guard, saved):
    clean = len(sites) + int(guard.sum())
    fees = clean + 2 - guard.astype(int)
    if not saved.all():
        checked = query[1:][~saved].astype(bool)
        truth = correct[1:][~saved].copy()
        truth[np.arange(len(truth)), sites[~saved]] ^= True
        order = checked.cumsum(1, dtype=np.int16)
        failures = np.maximum.accumulate(np.where(checked & ~truth, order, -1000), axis=1)
        last = np.maximum.accumulate(np.where(checked, np.arange(680), -1), axis=1)
        earlier = np.roll(last, 1, axis=1)
        earlier[:, 0] = -1
        reviewed = checked & ((order - failures <= 3) | (due - earlier >= 23))
        fees[~saved] = checked.sum(axis=1) + reviewed.sum(axis=1)
    return max(int(fees.max()), clean + int(guard.any())), fees.astype("<u2").tobytes()


def single(batch, target, hold, plan, cuts):
    a, q, k = batch.transpose(1, 0, 2)
    sites = np.flatnonzero(q[0])
    demand(len(q) == len(sites) + 1 and len(sites) >= 85, "incomplete path")
    right = a == target
    ok = right[0, sites]
    kept = (k == hold).sum(1)
    hits = timely(right, cuts)
    late = (hits[0] & ~hits[1:]).any(axis=1)
    dropped = kept[1:] < kept[0]
    damage = late | dropped
    due = next_planned(plan)
    far = (due[sites] - np.r_[-1, sites[:-1]]) >= 23
    age = history(ok)
    extra = guards(ok, age, far)
    saved = guards(~ok, age, far)
    exposed = ~saved
    fees, sheet = bills(q, right, sites, due, extra[4], saved[4])
    stats = np.column_stack(
        [
            extra.sum(1),
            (exposed & late).sum(1),
            (exposed & dropped).sum(1),
            (exposed & damage).sum(1),
            (exposed & damage & (age >= 1000)).sum(1),
        ]
    )
    return len(sites), int(hits[0].sum()), stats, fees, sheet


def scores(folder, source, groups, base):
    h = hashlib.sha256()
    ledger = hashlib.sha256()
    recorded = {}
    with gzip.open(folder, "rb") as archive:
        for family, n in groups.items():
            rows = []
            for r in range(n):
                table = np.zeros((6, 5), int)
                sites = on_time = 0
                worst = []
                for i in range(20):
                    if family in GROUPS:
                        cuts, plan = settings(family, r, i)
                    elif family in PAIRS:
                        cuts, plan = offset_plan(family, r)
                    else:
                        cuts, plan = challenge(family, r, i)
                    truth = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
                    batch = read_family(archive, h)
                    count, hits, stats, peak, costs = single(
                        batch, truth, base[(i + 10) % 20], plan, cuts
                    )
                    ledger.update(costs)
                    sites += count
                    on_time += hits
                    table += stats
                    worst.append(peak)
                passed = (on_time == 80) & (table[:, 3] == 0) & (table[:, 0] * 4 <= sites)
                if source:
                    old = source["groups"][family][r]
                    demand([sites, on_time] == old["counts"][:2], "old scores")
                    demand(
                        [row[:4] for row in table[[0, 1, 2, 5]].tolist()]
                        == [old["rules"][j][:4] for j in [0, 1, 4, 8]],
                        "old controls",
                    )
                rows.append(
                    dict(
                        sites=sites,
                        timely=on_time,
                        table=table.tolist(),
                        peaks=worst,
                        passed=passed.tolist(),
                    )
                )
                print(family, r, table[4].tolist(), bool(passed[4]), flush=True)
            recorded[family] = rows
        demand(not archive.read(1), "extra content")
    if source:
        demand(h.hexdigest() == source["trace"], "archived branches")
    return dict(trace=h.hexdigest(), costs=ledger.hexdigest(), groups=recorded)


def report(paths):
    demand(digest(ROOT / "research/SILENCE_PROTOCOL.md") == PLAN, "design")
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    results = {}
    parents = {}
    for (name, groups), path in zip(STUDIES.items(), paths, strict=True):
        source = None
        if name != "silence":
            parent = ROOT / f"research/evidence/{name}.json"
            parents[name] = digest(parent)
            source = json.loads(parent.read_bytes())
        results[name] = scores(path, source, groups, base)
    return dict(
        schema="tfcd.silence.v1",
        protocol=PLAN,
        parents=parents,
        rules=RULES,
        columns=["extra", "late", "hold", "either", "no_past"],
        studies=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledgers", type=Path, nargs=3)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    write(opt.output, report(opt.ledgers))
