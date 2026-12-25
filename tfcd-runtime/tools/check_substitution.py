"""Rebuild every audit and causal decision for the substitution controls independently."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_disjoint import draw, parse
from check_handover import equal_plan
from check_quorum import bits
from check_validity import ROOT, require, sha

PLAN = "6f7967130f3096a6c6cd921e3d63777a3f7a426890f46cb356dee558cde7292e"
PARENT = "bb05ef986eda2a6c29334044f492df2a09660516cf70cfe05ea827e16e399af7"
SCENARIOS = ("even", "random", "late", "common", "stale")


def audit(case, seed, original, target):
    def rng(k):
        return np.random.default_rng([25122603, *seed, k])

    if case == "random":
        asked = np.r_[np.arange(64), 64 + rng(5).choice(616, size=276, replace=False)]
    else:
        asked = equal_plan(int(rng(3).integers(0, 616)))
    mask = np.zeros(680, dtype=int)
    mask[asked] = 1
    require(mask.sum() == 340, "schedule")
    errors = (rng(4).uniform(size=3400).reshape(-1, 5) < 0.01).astype(int)
    truth = np.repeat(target[:, None], 5, axis=1)
    if case == "stale":
        truth[:, :3] = original[:, None]
    ballot = truth ^ errors
    if case == "common":
        ballot = np.where((rng(6).uniform(size=680) < 0.2)[:, None], ballot[:, :1], ballot)
    result = (ballot.sum(axis=1) >= 3).astype(int)
    cost = 1 + np.argmax(np.cumsum(ballot == result[:, None], axis=1) == 3, axis=1)
    return mask, result * mask, int(mask @ cost), int(mask @ (result != target))


def retrieve(x, mask, labels, lag, k, pinned):
    available = np.flatnonzero(mask)
    count = np.searchsorted(available, np.arange(len(x)) - lag)
    if pinned:
        count = count.clip(max=k)
    rank = count[:, None] - np.arange(1, k + 1)
    pos = np.where(rank >= 0, available[rank.clip(min=0)], -1)
    squared = ((x[pos] - x[:, None]) ** 2).sum(axis=2)
    squared[pos == -1] = np.inf
    best = np.argsort(squared, kind="stable", axis=1)[:, :5]
    voters = np.take_along_axis(pos, best, axis=1)
    votes = np.where(voters >= 0, labels[voters] * 2 - 1, 0).sum(axis=1)
    latest = voters.max(axis=1)
    return np.where(votes == 0, (latest >= 0) & (labels[latest] == 1), votes > 0).astype(int)


def route(c, h, mask, labels, lag):
    sources = np.flatnonzero(mask)
    delivered = np.searchsorted(sources, np.arange(len(h)) - lag)
    diffs = np.where(c == h, 0, np.where(c == labels, 1, -1))
    score = np.r_[0, np.cumsum(diffs[sources])]
    support = score[delivered] > score[np.maximum(delivered - 3, 0)]
    return np.where(support, c, h)


def record(cell, owners, y, paths, votes, wrong):
    cell.setdefault("cost", Counter()).update(queries=340, votes=votes, wrong=wrong)
    people = cell.setdefault("people", {})
    totals = cell.setdefault("total", {})
    names = list(paths)
    choices = np.stack([paths[k][60:] for k in names])
    correct = choices == y[60:]
    differing = choices != paths["local"][60:]
    for i, name in enumerate(names):
        hits, uses, wins = (
            int(correct[i].sum()),
            int(differing[i].sum()),
            int((differing[i] & correct[i]).sum()),
        )
        totals.setdefault(name, Counter()).update(hits=hits, uses=uses, wins=wins, gain=2 * wins - uses)
    for owner in np.unique(owners):
        keep = owners[60:] == owner
        bucket = people.setdefault(int(owner), Counter())
        bucket.update(n=int(keep.sum()))
        bucket.update(dict(zip(names, correct[:, keep].sum(axis=1).tolist(), strict=True)))


def decide(cell, changing):
    people = cell.pop("people")
    rows = [people[i] for i in sorted(people)]
    totals = cell["total"]
    sizes = np.array([r["n"] for r in rows])
    require(
        len(rows) == 15 and sizes.sum() == 37200 and min(sizes) > 0 and cell["cost"]["queries"] == 20400,
        "coverage",
    )
    for metric in totals.values():
        require(metric["hits"] == metric["gain"] + totals["local"]["hits"], "attribution")
    index = np.random.default_rng(25122604).integers(15, size=(10000, 15))
    tests = {}
    refs = [
        "local",
        "dual",
        "short",
        "use_matched",
        "use_own",
        "use_native",
        "use_early",
        "use_short",
        "use_opposite",
    ]
    for name in refs:
        delta = np.array([r["use_dual"] - r[name] for r in rows])
        gaps = delta / sizes
        lo, hi = np.quantile(gaps[index].mean(axis=1), [0.025, 0.975])
        net = int(delta.sum())
        if name == "dual" or (not changing and name != "local"):
            passed = net >= 0
        elif changing:
            passed = lo > 0
        else:
            passed = lo > -0.02
        tests[name] = dict(
            mean=round(float(gaps.mean()), 12),
            ci95=np.round([lo, hi], 12).tolist(),
            net=net,
            passed=bool(passed),
        )
    cell.update(
        tests=tests,
        relative=tests["local"]["passed"] and tests["dual"]["passed"],
        specific=all(t["passed"] for t in tests.values()),
    )


def check_session(f, key, pool, source, table, groups):
    side, rep, i = key
    x, original, owners = draw(pool, side, rep, i, source.mean(0), source.std(0))
    order = np.random.default_rng([25122603, *key, 1]).permutation(np.arange(680))
    x, original, owners = x[order], original[order], owners[order]
    cuts = np.random.default_rng([25122603, *key, 2]).integers(0, 64, 4) + np.array([128, 268, 388, 528])
    changed = original ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
    reference = {}
    fixed_outputs = {}
    for case in SCENARIOS:
        lag = 8 if case == "late" else 4
        for world, target in (("fixed", original), ("reversing", changed)):
            mask, labels, votes, wrong = audit(case, key, original, target)
            h = retrieve(x, mask, labels, lag, 64, False)
            early = retrieve(x, mask, labels, lag, 64, True)
            short = retrieve(x, mask, labels, lag, 16, False)
            for past in ("fixed", "reversing"):
                row = json.loads(next(f))
                require(
                    (row["case"], tuple(row["key"]), row["past"], row["world"], row["cuts"])
                    == (case, key, past, world, cuts.tolist()),
                    "order",
                )
                require(
                    np.array_equal(mask, bits(row, "queries"))
                    and np.array_equal(labels, bits(row, "labels"))
                    and (row["votes"], row["wrong"]) == (votes, wrong),
                    "ballots",
                )
                donor = table[1 - side, past, rep, i]
                candidates = dict(
                    early=early,
                    short=short,
                    opposite=1 - h,
                    dual=bits(donor["dual64"], "hold")[order],
                    matched=bits(donor["dual64"]["k64"], "hold")[order],
                    native=bits(donor["native"], "hold")[order],
                    own=bits(donor["knn64"], "hold")[order],
                )
                paths = dict(local=h, **candidates)
                paths.update(
                    {"use_" + name: route(c, h, mask, labels, lag) for name, c in candidates.items()}
                )
                require(
                    set(paths) == set(row["actions"])
                    and all(np.array_equal(bits(row["actions"], k), a) for k, a in paths.items()),
                    "readout",
                )
                if world == "fixed":
                    reference[past] = labels, paths
                    signature = (row["queries"], row["labels"], votes, wrong, row["actions"])
                    if case == "even":
                        fixed_outputs[past] = signature
                    if case == "stale":
                        require(fixed_outputs[past] == signature, "change without a new label")
                else:
                    before, old = reference[past]
                    changes = np.flatnonzero(before != labels)
                    end = int(changes[0]) + lag + 1 if len(changes) else 680
                    require(
                        all(np.array_equal(a[:end], old[n][:end]) for n, a in paths.items()),
                        "anticipation",
                    )
                group = groups.setdefault("/".join([case, str(side), past, world]), {})
                record(group, owners, target, paths, votes, wrong)


def verify(har, donor, folder):
    result = json.loads((folder / "substitution.json").read_bytes())
    events = folder / "events.jsonl"
    prior = ROOT / "research/evidence/disjoint.json"
    source = json.loads(prior.read_bytes())
    require(
        sha(prior) == PARENT == result["source"]
        and sha(events) == result["trace"]
        and sha(har) == source["har"]
        and sha(donor) == source["trace"]
        and sha(ROOT / "research/SUBSTITUTION_PROTOCOL.md") == PLAN == result["protocol"],
        "source",
    )
    table = {}
    with donor.open() as f:
        for line in f:
            row = json.loads(line)
            table.setdefault((row["side"], row["world"], row["rep"], row["i"]), {})[row["variant"]] = row
    require(len(table) == 240 and all(len(r) == 4 for r in table.values()), "training populations")
    data = list(parse(har))
    groups = {}
    n = 0
    with events.open() as f:
        for side in (0, 1):
            for rep in range(3):
                for i in range(20):
                    check_session(f, (side, rep, i), data[side], data[1 - side][0], table, groups)
                    n += 20
                print("Checked", n, flush=True)
        require(not f.read() and n == 2400 == result["streams"] and len(groups) == 40, "streams")
    summary = {}
    for key, cell in groups.items():
        case, _, _, world = key.split("/")
        decide(cell, world == "reversing")
        require(result["groups"][key] == cell, "totals " + key)
        summary.setdefault(case, Counter()).update(
            relative=int(cell["relative"]), specific=int(cell["specific"])
        )
    accepted = {
        gate: all(row[gate] == 8 for case, row in summary.items() if case != "stale")
        for gate in ("relative", "specific")
    }
    require(
        result["groups"] == groups and result["summary"] == summary and result["accepted"] == accepted,
        "verdict",
    )
    print("Verified substitution", accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("donor", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.har, args.donor, args.out)
