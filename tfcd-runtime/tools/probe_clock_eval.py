"""Measure a fixed, delayed recheck schedule. The model and local memory code are unchanged."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_substitution import route
from check_validity import ROOT, require, sha
from disjoint_eval import banks
from quorum_eval import pack
from requery_eval import neighbors
from substitution_eval import assemble

PLAN = "4086fc4809e1c6f411c0194c343b9d43a6c288ac0694357973ece783c32726e7"
PARENT = "f4750d1f861857f436bd68ad71202fae2bba2913e13c40de956757a5ee6a76d8"
PROTOCOL = ROOT / "research/PROBE_CLOCK_PROTOCOL.md"
SOURCE = ROOT / "research/evidence/two-probes.json"
WORLDS = ("fixed", "whole", "zero", "one", "sender", "receiver", "stale", "split")
FAULTS = ("clean", "one_fault", "late_fault", "burst")
ARMS = ("dense", "sparse", "third", "consecutive")
METHODS = (
    "C",
    "M",
    "L",
    "G",
    "local_dense",
    "local_sparse",
    *(a + "_" + b for a in ARMS for b in ("back", "matched", "direct", "direct_M", "ceiling")),
)


def schedule(n, period):
    t = np.arange(n)
    zero = t % period == 1
    one = t % period == (3 if period == 6 else 5)
    fresh = (t % 2 == 1) & ~zero & ~one
    return zero, one, fresh


def worlds(fixed, changed, owner, case):
    active = fixed != changed
    desire = np.zeros((2, len(fixed)), dtype=bool)
    if case in ("whole", "receiver", "stale"):
        desire[:] = active
    elif case in ("zero", "one"):
        desire[int(case == "one")] = active
    actual = (
        (fixed ^ ((owner <= 15) & active))
        if case == "split"
        else fixed ^ desire[fixed, np.arange(len(fixed))]
    )
    current = fixed if case == "stale" else actual
    return actual, current, desire


def profile(times, n, changed, fault):
    wrong = np.arange(len(times)) % 3
    flips = {"clean": wrong < 0, "one_fault": wrong == 0, "late_fault": wrong == 2, "burst": wrong < 2}[
        fault
    ]
    replies = changed[times] ^ flips
    pad = np.r_[False, False, False, replies]
    stop = np.searchsorted(times, np.arange(n) - 4)
    last = pad[stop + 2]
    majority = (last.astype(int) + pad[stop + 1] + pad[stop]) >= 2
    same = np.flatnonzero(replies[1:] == replies[:-1]) + 1
    closed = np.searchsorted(same, stop)
    confirmed = np.r_[False, replies[same]][closed]
    return replies, majority, last, confirmed


def observe(phase, truth, case, donor_ids, fault):
    flags = np.zeros((4, 2, len(phase)), dtype=bool)
    responses = np.zeros((2, len(phase)), dtype=bool)
    for b in (0, 1):
        change = truth[b]
        if case in ("stale", "receiver"):
            change = np.zeros_like(change)
        if case == "sender":
            change = phase
        if case == "split":
            change = phase & (donor_ids[b] <= 15)
        for j, period in enumerate((6, 8)):
            times = np.flatnonzero(schedule(len(phase), period)[b])
            observed, flags[j, b], latest, confirmed = profile(times, len(phase), change, fault)
            responses[j, times] = observed ^ bool(b)
            if not j:
                flags[2, b], flags[3, b] = latest, confirmed
    return flags, responses


def locals_for(x, current):
    n = len(current)
    t = np.arange(n)
    return [neighbors(x, mask, current) for mask in (t % 2 == 1, schedule(n, 6)[2], schedule(n, 8)[2])]


def issue(c, m, local, current, flags, target):
    i = np.arange(len(c))
    long, dense, sparse = local
    g = np.where(i < 14, c, route(c, long, i % 2 == 1, current, 4))
    output = [c, m, long, g, dense, sparse]
    for k, bank in enumerate(flags):
        h = sparse if k == 1 else dense
        fc = bank[c, i]
        fm = bank[m, i]
        output.extend(
            (np.where(fc, h, c), np.where(fm, h, m), c ^ fc, m ^ fm, np.where(c == target, c, h))
        )
    return np.stack(output)


def measure(cell, flags, desired, case, fault, cuts, answers, target):
    stats = cell.setdefault("audit", Counter())
    stats.update(
        streams=1, all=len(target), scored=len(target) - 60, queries=len(target) // 2, events=len(cuts)
    )
    hits = answers == target
    keep = hits[:, 60:].sum(axis=1)
    cell.setdefault("hits", np.zeros_like(keep))[:] += keep
    windows = np.lib.stride_tricks.sliding_window_view(hits, 20, axis=1).sum(axis=2)
    for cut in cuts:
        qualifies = (windows[:, cut : cut + 23] >= 19).any(axis=1)
        cell.setdefault("reached", np.zeros_like(keep))[:] += qualifies
    for k, arm in enumerate(ARMS):
        record = cell.setdefault(arm, Counter())
        raised = flags[k].any(axis=0)
        record.update(raised=int(raised.sum()))
        if case == "split":
            continue
        right = np.all(flags[k] == desired, axis=0)
        record.update(wrong=int((~right).sum()))
        for cut in cuts:
            where = np.flatnonzero(right[cut : cut + 24])
            record.update(found=int(len(where) > 0), end=int(right[cut + 23]))
            delay = str(int(where[0]) + 1) if len(where) else "miss"
            cell.setdefault("first_" + arm, Counter()).update([delay])
        if arm == "dense" and case in WORLDS[:4] and fault != "burst":
            for left, right_edge in zip([0, *cuts], [*cuts, len(target)], strict=True):
                require(right[left + 22 : right_edge].all(), "stable interval")
            require(case != "fixed" or not raised.any(), "false alarm")


def finish(groups):
    counts = Counter()
    for name, row in groups.items():
        require(
            row["audit"] == dict(streams=60, all=40800, scored=37200, queries=20400, events=240), "size"
        )
        for key in ("hits", "reached"):
            row[key] = row[key].tolist()
        _, _, case, fault = name.split("/")
        if case not in WORLDS[:4] or fault == "burst":
            continue
        counts["cells"] += 1
        for m in (2, 3, 7):
            counts[METHODS[m]] += int(row["hits"][6] >= row["hits"][m])
        counts["all"] += int(row["hits"][6] >= max(row["hits"][m] for m in (2, 3, 7)))
    require(len(groups) == 128 and counts["cells"] == 48, "comparisons")
    return counts


def run(har, donor, out):
    require(sha(PROTOCOL) == PLAN and sha(SOURCE) == PARENT, "frozen design")
    prior = json.loads((ROOT / "research/evidence/disjoint.json").read_bytes())
    require(sha(har) == prior["har"] and sha(donor) == prior["trace"], "inputs")
    anchors = json.loads(SOURCE.read_bytes())["anchors"]
    pools = banks(har)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "events.jsonl.gz"
    groups = {}
    total = 0
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4) as trace,
    ):
        for key, x, fixed, changed, cuts, sources, owner in assemble(har, donor):
            side, rep, i = key
            cache = {}
            for case in WORLDS:
                target, current, desired = worlds(fixed, changed, owner, case)
                code = pack(current)
                if code not in cache:
                    cache[code] = locals_for(x, current)
                for past, values in sources.items():
                    ids = anchors[f"{side}/{rep}/{i}/{past}"]["rows"]
                    _, labels, owners = pools[1 - side]
                    require(labels[ids].tolist() == [0, 1], "unverified donor references")
                    c, m = values["dual"].astype(int), values["matched"].astype(int)
                    for fault in FAULTS:
                        flags, probes = observe(fixed != changed, desired, case, owners[ids], fault)
                        votes = issue(c, m, cache[code], current, flags, target)
                        group = groups.setdefault(f"{side}/{past}/{case}/{fault}", {})
                        measure(group, flags, desired, case, fault, cuts, votes, target)
                        tx = [
                            *key,
                            past,
                            case,
                            fault,
                            cuts,
                            pack(current[1::2]),
                            pack(probes),
                            pack(flags),
                            pack(votes),
                        ]
                        trace.write((json.dumps(tx, separators=(",", ":")) + "\n").encode("ascii"))
                        total += 1
            if total % 1280 == 0:
                print("Measured", total, flush=True)
    checks = finish(groups)
    fees = {str(p): [int(a.sum()) for a in schedule(680, p)] for p in (6, 8)}
    require(total == 7680 and all(sum(q) == 340 for q in fees.values()), "budget")
    report = dict(
        protocol=PLAN,
        parent=PARENT,
        har=sha(har),
        donor=sha(donor),
        trace=sha(path),
        fees=fees,
        streams=total,
        ticks=total * 680,
        methods=list(METHODS),
        groups=groups,
        comparison=checks,
    )
    with (out / "probe-clock.json").open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print("Checked", checks, fees)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "donor", "out"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    run(args.har, args.donor, args.out)
