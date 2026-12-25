"""Independent reconstruction of who was asked, when each response arrived and which answer was used."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_disjoint import draw, parse
from check_personal import unpack
from check_quorum import bits
from check_requery import table
from check_two_probes import recover
from check_validity import ROOT, require, sha

PLAN = "4086fc4809e1c6f411c0194c343b9d43a6c288ac0694357973ece783c32726e7"
PARENT = "f4750d1f861857f436bd68ad71202fae2bba2913e13c40de956757a5ee6a76d8"
WORLDS = ["fixed", "whole", "zero", "one", "sender", "receiver", "stale", "split"]
FAULTS = ["clean", "one_fault", "late_fault", "burst"]
NAMES = ["dense", "sparse", "third", "consecutive"]
OUTPUTS = ["C", "M", "L", "G", "local_dense", "local_sparse"] + [
    f"{b}_{t}" for b in NAMES for t in ("back", "matched", "direct", "direct_M", "ceiling")
]


def check_slots(period, n):
    assignment = []
    for i in range(n // 2):
        pattern = [0, 1, 2] if period == 6 else [0, 2, 1, 2]
        assignment.append(pattern[i % len(pattern)])
    return [np.arange(1, n, 2)[np.asarray(assignment) == k] for k in range(3)]


def delivered(phase, group, world, fault):
    n = len(phase)
    response = np.zeros((2, n), dtype=int)
    live = np.zeros((4, 2, n), dtype=bool)
    causes = {"clean": (), "one_fault": (0,), "late_fault": (2,), "burst": (0, 1)}
    for j, period in enumerate((6, 8)):
        for b, queries in enumerate(check_slots(period, n)[:2]):
            window = []
            for k, t in enumerate(queries):
                changes = {"whole", "sender", ("zero", "one")[b]}
                affected = bool(world in changes or (world == "split" and group[b] <= 15))
                mismatch = bool(affected and phase[t]) ^ (k % 3 in causes[fault])
                response[j, t] = b ^ int(mismatch)
                window.append(mismatch)
                at = slice(t + 5, t + 5 + period)
                live[j, b, at] = sum(window[-3:]) >= 2
                if period == 6:
                    live[2, b, at] = mismatch
                    if len(window) >= 2 and window[-1] == window[-2]:
                        live[3, b, t + 5 :] = mismatch
    return response, live


def local_paths(x, ordinary):
    n = len(x)
    long, choose, count = table(x, np.arange(1, n, 2), ordinary)
    smaller = [table(x, check_slots(p, n)[2], ordinary)[0] for p in (6, 8)]
    return long, choose, count, *smaller


def output(c, m, bank, live, y):
    local, route, count, dense, sparse = bank
    results = [c, m, local, np.where(count < 5, c, route(c, local)), dense, sparse]
    for j, flags in enumerate(live):
        new = []
        for v in (c, m):
            adjust = np.where(v == 0, flags[0], flags[1])
            new.append(v ^ adjust)
        fallback = sparse if j == 1 else dense
        pair = [np.where(alt == v, v, fallback) for v, alt in zip((c, m), new, strict=True)]
        results.extend([*pair, *new, np.where(fallback == y, y, c)])
    return np.stack(results)


def tally(row, hits, cuts, observed, goal):
    row.setdefault("audit", Counter()).update(streams=1, all=680, scored=620, queries=340, events=4)
    row.setdefault("hits", np.zeros(len(hits), dtype=int))[:] += hits.sum(axis=1) - hits[:, :60].sum(
        axis=1
    )
    scores = np.pad(hits.cumsum(axis=1), ((0, 0), (1, 0)))
    reached = row.setdefault("reached", np.zeros(len(hits), dtype=int))
    for offset in cuts:
        ends = np.arange(offset + 20, offset + 43)
        reached[:] += np.max(scores[:, ends] - scores[:, ends - 20], axis=1) >= 19
    for j, arm in enumerate(NAMES):
        stats = row.setdefault(arm, Counter())
        flags = observed[j]
        stats.update(raised=int(np.count_nonzero(flags[0] | flags[1])))
        if goal is None:
            continue
        different = (flags[0] != goal[0]) | (flags[1] != goal[1])
        stats.update(wrong=int(different.sum()))
        for cut in cuts:
            stop = next((t for t in range(cut, cut + 24) if not different[t]), None)
            stats.update(found=int(stop is not None), end=int(not different[cut + 23]))
            row.setdefault("first_" + arm, Counter()).update(
                ["miss" if stop is None else str(stop - cut + 1)]
            )
        if arm == "dense" and row["bounded"]:
            for start, end in zip([0, *cuts], [*cuts, 680], strict=True):
                require(not different[start + 22 : end].any(), "incomplete recovery")


def verify_session(f, key, raw, old, groups):
    side, rep, i = key
    z = raw[1 - side][0]
    x, labels, who = draw(raw[side], side, rep, i, z.mean(0), z.std(0))
    order = np.random.default_rng([25122603, *key, 1]).permutation(np.arange(680))
    x, labels, who = x[order], labels[order], who[order]
    cuts = (
        np.array([128, 268, 388, 528]) + np.random.default_rng([25122603, *key, 2]).integers(64, size=4)
    ).tolist()
    cycle = (np.searchsorted(cuts, np.arange(680), side="right") % 2).astype(bool)
    cache = {}
    for world in WORLDS:
        expected = np.stack(
            (
                cycle & (world in ("zero", "whole", "receiver", "stale")),
                cycle & (world in ("one", "whole", "receiver", "stale")),
            )
        )
        if world == "split":
            target = labels ^ (cycle & (who <= 15))
        else:
            target = labels ^ np.where(labels, expected[1], expected[0])
        observed = labels if world == "stale" else target
        signature = observed.tobytes()
        if signature not in cache:
            cache[signature] = local_paths(x, observed)
        for past in ("fixed", "reversing"):
            probes, c, m = old[side, past, rep, i]
            for fault in FAULTS:
                record = json.loads(next(f))
                require(len(record) == 11 and record[:7] == [*key, past, world, fault, cuts], "identity")
                checks, alerts = delivered(cycle, probes, world, fault)
                answers = output(c[order], m[order], cache[signature], alerts, target)
                for code, expected_bits in zip(
                    record[7:], (observed[1::2], checks, alerts, answers), strict=True
                ):
                    require(
                        np.array_equal(unpack(code, expected_bits.size), expected_bits.ravel()),
                        "reply or action",
                    )
                name = f"{side}/{past}/{world}/{fault}"
                bounded = world in WORLDS[:4] and fault != "burst"
                cell = groups.setdefault(name, dict(bounded=bounded))
                tally(cell, answers == target, cuts, alerts, expected if world != "split" else None)


def verify(har, donor, folder):
    path = folder / "events.jsonl.gz"
    report = json.loads((folder / "probe-clock.json").read_bytes())
    previous = ROOT / "research/evidence/two-probes.json"
    source = json.loads((ROOT / "research/evidence/disjoint.json").read_bytes())
    require(
        sha(previous) == PARENT == report["parent"]
        and sha(ROOT / "research/PROBE_CLOCK_PROTOCOL.md") == PLAN == report["protocol"],
        "design",
    )
    require(
        report["trace"] == sha(path)
        and report["har"] == sha(har) == source["har"]
        and report["donor"] == sha(donor) == source["trace"]
        and report["methods"] == OUTPUTS,
        "identity",
    )
    anchors = recover(har, donor)
    require(anchors == json.loads(previous.read_bytes())["anchors"], "old labels")
    data = list(parse(har))
    old = {}
    with donor.open() as src:
        for line in src:
            r = json.loads(line)
            if r["variant"] != "dual64":
                continue
            s, p, k, i = 1 - r["side"], r["world"], r["rep"], r["i"]
            anchor = anchors[f"{s}/{k}/{i}/{p}"]
            require(anchor["answers"] == [0, 1], "opposite anchors")
            old[s, p, k, i] = data[1 - s][2][anchor["rows"]], bits(r, "hold"), bits(r["k64"], "hold")
    groups = {}
    with gzip.open(path, "rt", encoding="ascii") as f:
        for side in (0, 1):
            for rep in range(3):
                for i in range(20):
                    verify_session(f, (side, rep, i), data, old, groups)
                print("Clock checked", side, rep, flush=True)
        require(
            not f.read()
            and report["streams"] == 7680
            and report["ticks"] == 5222400
            and len(groups) == 128,
            "coverage",
        )
    count = Counter()
    for k, r in groups.items():
        if r.pop("bounded"):
            count.update(cells=1)
            ours = r["hits"][6]
            diff = [int(ours) - int(r["hits"][j]) for j in (2, 3, 7)]
            count.update(
                L=int(diff[0] >= 0),
                G=int(diff[1] >= 0),
                dense_matched=int(diff[2] >= 0),
                all=int(min(diff) >= 0),
            )
        for metric in ("reached", "hits"):
            r[metric] = r[metric].tolist()
        require(r == report["groups"][k], "statistic " + k)
    fees = {str(k): [len(v) for v in check_slots(k, 680)] for k in (6, 8)}
    require(
        groups == report["groups"] and count == report["comparison"] and report["fees"] == fees, "summary"
    )
    print("Verified all timing, choices and utility counts", count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "donor", "out"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    verify(args.har, args.donor, args.out)
