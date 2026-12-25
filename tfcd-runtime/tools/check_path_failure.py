"""Rebuild path budgets using chronological reply trees and histograms of integer or rational losses."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path

from check_qualified_check import ROOT, account, alternatives, offers, prepare, require, sha

PLAN = "6d8260e151650fa0bd4cb7e12957769afe30a107f9694044790e15f9f22b93b7"
SOURCE = "51dcccd4b8168463828d0a3ca0f46ae0871d02513d296eeab341dee9cc44b118"


def failure(base, histogram, goal):
    """Deduct entire equal-loss buckets until the first insufficient balance."""
    require(base >= goal and sum(histogram.values()) <= 7680, "bad clean baseline")
    slack = base - goal
    taken = 0
    for drop in sorted(histogram, reverse=True):
        require(drop > 0 and histogram[drop] >= 1, "negative change")
        safe = int(slack // drop)
        if safe < histogram[drop]:
            prev = goal + slack - safe * drop
            return [taken + safe + 1, str(prev), str(prev - drop)]
        taken += histogram[drop]
        slack -= histogram[drop] * drop
    return None


def replies(path):
    wanted = tuple(offers(path, "started"))
    if not wanted:
        return []
    seq = tuple((r[0], r[5] > 0) for r in wanted)
    paths = alternatives("started", seq)
    # The honest child is visited first. The last alternative in depth-first
    # traversal therefore flips the very first reachable receipt.
    results = []
    for choices in (paths[0], *reversed(paths[1:])):
        bottom, values = account(wanted, choices)
        require(bottom == 0, "unprotected balance")
        values[192] = -sum(p[1] for p in choices)
        results.append(values)
    require(len(results) == 1 - results[0][192], "incomplete fault positions")
    return results


def check_arm(raw, size, draws, expected):
    timed = defaultdict(dict)
    for line, record in zip(raw, prepare(raw, draws=draws), strict=True):
        key = line[1:6]
        t = int.from_bytes(line[7:9], "big")
        require(t not in timed[key] and line[9] <= size, "duplicate or empty recipient")
        timed[key][t] = record
    baseline = Counter()
    losses = defaultdict(Counter)
    faults = defaultdict(Counter)
    number = Counter()
    paths = 0
    for events in timed.values():
        variants = replies([events[j] for j in sorted(events)])
        if not variants:
            continue
        paths += 1
        clean = variants[0]
        baseline.update(clean)
        keys = set().union(*(v.keys() for v in variants))
        for col in keys:
            risk = clean[col] - min(v[col] for v in variants)
            if risk:
                losses[col][risk] += 1
        for fault, branch in enumerate(variants[1:], 1):
            number[fault] += 1
            faults[fault].update(branch)
            faults[fault].subtract(clean)
    target = expected["required"]
    cap = len(raw)
    limit = (expected["methods"]["first"]["risk"]["single"]["votes"] * 9) // 10
    require(paths <= 7680 and -baseline[192] == sum(number.values()), "billed histories")
    each = range(160, 160 + size)
    for k in range(160):
        require(failure(baseline[k], losses[k], int(k >= 128)) is None, "failed cell")
    people = [failure(baseline[col], losses[col], 0) for col in each]
    owners = min((a[0] for a in people if a), default=None)
    # Strictly positive rational surplus. Convert to its least common
    # denominator before testing the first nonpositive value.
    scale = lcm(baseline[191].denominator, *(d.denominator for d in losses[191]))
    above = failure(
        baseline[191] * scale, Counter({int(x * scale): n for x, n in losses[191].items()}), 1
    )
    if above:
        above = [above[0], str(Fraction(above[1]) / scale), str(Fraction(above[2]) / scale)]

    def expense(maximum):
        r = failure(baseline[192], losses[192], -maximum)
        return [r[0], str(-int(r[1])), str(-int(r[2]))] if r else None

    gain = failure(baseline[190], losses[190], target)
    vote = expense(cap)
    saving = expense(limit)
    first = dict(gain=gain, random=above, votes=vote, people=owners, cells=None, saving=saving)
    base = min(7681, owners or 7681, *(v[0] for v in (gain, above, vote) if v)) - 1
    final = min(base, saving[0] - 1) if saving else base
    sync = []
    for at, changed in sorted(faults.items()):
        changed.update(baseline)
        minimum = min(changed[k] for k in each)
        harmed = sum(changed[k] < 0 for k in each)
        spent = -changed[192]
        cells = sum(all(changed[j + 32 * k] >= int(k == 4) for k in range(5)) for j in range(32))
        passed = (
            not harmed and spent <= cap and changed[190] >= target and changed[191] > 0 and cells == 32
        )
        sync.append(
            [
                at,
                number[at],
                spent,
                changed[190],
                minimum,
                harmed,
                cells,
                int(passed),
                int(passed and spent <= limit),
            ]
        )
    return dict(
        paths=paths,
        clean=-baseline[192],
        goal=target,
        limit=cap,
        save_limit=limit,
        first_failure=first,
        personal=people,
        base_safe=base,
        safe=final,
        shared=sync,
    )


def verify(folder, report):
    root = ROOT / "research"
    prior = root / "evidence/qualified-check.json"
    require(
        sha(root / "PATH_FAILURE_PROTOCOL.md") == PLAN
        and sha(prior) == SOURCE
        and sha(folder / "qualified-check.json") == SOURCE,
        "sources",
    )
    ref = json.loads(prior.read_bytes())
    require(json.loads((folder / "trace.json").read_bytes()) == ref["trace"], "ledger")
    trials = {}
    for name, meta in ref["trace"]["trials"].items():
        with gzip.open(folder / (name + ".bin.gz")) as f:
            stream = f.read(19 * meta["events"] + 1)
        require(
            len(stream) == 19 * meta["events"] and hashlib.sha256(stream).hexdigest() == meta["disputes"],
            "record hash",
        )
        raw = [stream[k : k + 19] for k in range(0, len(stream), 19)]
        first = meta["draws"][0] - meta["origin"]
        trials[name] = {}
        for k, tag in enumerate(("native", "dual64")):
            records = [item for item in raw if item[0] == k]
            trials[name][tag] = check_arm(
                records, meta["population"], range(first, first + 24), ref["trials"][name][tag]
            )
    expected = dict(schema="tfcd.path-failure.v1", protocol=PLAN, source=SOURCE, trials=trials)
    require(expected == json.loads(report.read_bytes()), "verified thresholds")
    print("Verified individual, aggregate, budget and common-ordinal failure counts in all panels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    verify(**vars(parser.parse_args()))
