"""Check a no-query allowance using original HAR positions and outstanding action masks."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_file_order import DRAW, positions, read
from check_seed_receipt import offers, schedule
from check_validity import ROOT, require, sha


def blocks(har, folder):
    people, labels, _, paired = read(har)
    with gzip.open(folder / "contexts.gz") as f:
        for track, seed in DRAW.items():
            if track == "margin":
                continue
            for world in ("reversing", "fixed"):
                group = []
                for i in range(20):
                    row = json.loads(next(f))
                    require((track, world, i) == (row["track"], row["world"], row["index"]), "block")
                    gen = np.random.default_rng([seed + i + 200, 56])
                    ids = gen.permutation(
                        np.hstack(
                            [
                                gen.choice(np.flatnonzero(labels == k), size=340, replace=False)
                                for k in (4, 5)
                            ]
                        )
                    )
                    require(
                        people[ids].tolist() == row["person"]
                        and list(map(int, row["truth"])) == (labels[ids] - 4).tolist(),
                        "identities",
                    )
                    group.append((ids, row))
                yield track + "/" + world, group, paired
        require(not f.read(), "end")


def individuals(rows, paired, model):
    for i, (ids, row) in enumerate(rows):
        path = row["paths"][model]
        banks = path["banks"].copy()
        base = banks.pop(path["end"])
        h = row["refs"]["recent24"]
        require(path["reads"]["local"] == h, "independent fallback")
        for who in sorted(set(row["person"])):
            seen = {j: int(ids[j]) for j, person in enumerate(row["person"]) if who == person}
            seq = positions(seen, paired)
            seq.update({"full/draw": list(seen), "full/file": sorted(seen, key=seen.get)})
            for tag, order in seq.items():

                def bits(record, order=order):
                    return int("".join(record[p] for p in reversed(order)), 2)

                opts = [bits(r) for r in (base, h, *banks)]
                yield tag, i, who, len(order), bits(row["truth"]), opts, bits(row["refs"]["knn48"])


def word(n, bits):
    return bytes((bits >> j) & 1 for j in range(n))


def trace(n, disagree, errors, method):
    initial = disagree & -disagree
    taken = initial
    if method != "once":
        for j in range(initial.bit_length(), n):
            if not (disagree >> j) & 1:
                continue
            mature = (1 << max(j - 4, 0)) - 1
            correct = taken & mature & errors
            if method == "first":
                if not (correct & initial):
                    continue
                low = 2 * correct.bit_count() - taken.bit_count()
            else:
                low = 1 + 2 * correct.bit_count() - taken.bit_count()
            if low > 0:
                taken |= 1 << j
    return taken


def summarize(n, select, lost):
    first = select & -select
    other = select ^ first
    before = min(
        2 * (select & lost & ((1 << j) - 1)).bit_count() - (select & ((1 << j) - 1)).bit_count()
        for j in range(n + 1)
    )
    net = 2 * (select & lost).bit_count() - select.bit_count()
    require(before >= -1, "prefix")
    return [
        n - (lost ^ select).bit_count(),
        int(bool(first)),
        int(bool(first & lost)),
        (other & lost).bit_count(),
        (other & ~lost).bit_count(),
        int(before < 0),
        int(net < 0),
        before,
        int(net > 0),
        int(net == 0),
    ]


def verify_rows(records):
    base = {}
    count = Counter()
    trials = {}
    traces = {}
    floors = {}
    for tag, i, who, length, y, opts, ref in records:
        if tag not in base:
            base[tag] = np.zeros(11, dtype=int)
            traces[tag] = hashlib.sha256()
            floors[tag] = Counter()
            trials[tag] = {}
        count[tag] += 1
        n = length - 20
        d, h, knn, labeled = [s >> 20 for s in (opts[0], opts[1], ref, y)]
        c = offers(length, y, opts)
        missing = h ^ labeled

        def credit(method, missing=missing, c=c, h=h, n=n):
            checked, loan, _, _, _, marks = schedule(n, missing, h ^ c, method, 1)
            return h ^ (checked & missing) ^ loan, bytes(marks)

        paid, ticket = credit("rolling")
        late, wait = credit("late")
        points = [n - (v ^ labeled).bit_count() for v in (h, d, knn, c)]
        asked = int(h != c)
        active = (h ^ c) & -(h ^ c)
        limit = min(2, missing.bit_count())
        base[tag] += [
            n,
            *points,
            asked,
            int(bool(active & missing)),
            n - (paid ^ labeled).bit_count(),
            n - (late ^ labeled).bit_count(),
            limit,
            limit * asked,
        ]
        traces[tag].update(
            bytes([i, who, n]) + word(n, c) + word(n, paid) + ticket + word(n, late) + wait
        )
        for origin, choice in (("rolling", c), ("default", d), ("knn48", knn)):
            for method in ("first", "line", "once"):
                key = origin + "-" + method
                take = trace(n, h ^ choice, missing, method)
                if key == "rolling-first":
                    require(take == (h ^ late) | (active & ~missing), "first decision")
                traces[tag].update(word(n, h ^ take))
                entry = summarize(n, take, missing)
                floors[tag][key] = min(floors[tag][key], entry[7])
                trials[tag].setdefault(key, np.zeros(10, dtype=int))[:] += entry
    require(len(count) == 9 and set(count.values()) == {180}, "cases")
    view = {}
    for tag, values in trials.items():
        for key, arr in values.items():
            arr[7] = floors[tag][key]
        view[tag] = dict(
            ref=base[tag].tolist(),
            policies={k: v.tolist() for k, v in values.items()},
            trace=traces[tag].hexdigest(),
        )
    return view


def verify(har, folder, report):
    source = ROOT / "research/evidence"
    obj = json.loads(report.read_bytes())
    rebuilt = {}
    for label, rows, paired in blocks(har, folder):
        verified = {m: verify_rows(individuals(rows, paired, m)) for m in ("native", "dual64")}
        require(obj["cells"][label] == verified, label)
        rebuilt[label] = verified
        print(label, flush=True)
    require(
        obj
        == dict(
            schema="tfcd.first-risk.v1",
            protocol=sha(ROOT / "research/FIRST_RISK_PROTOCOL.md"),
            order=sha(source / "file-order.json"),
            parent=sha(source / "seed-receipt.json"),
            har=sha(har),
            ledger=sha(folder / "contexts.gz"),
            primary="rolling-first",
            fields=[
                "score",
                "tried",
                "first_win",
                "later_win",
                "later_loss",
                "prefix",
                "behind",
                "worst",
                "ahead",
                "equal",
            ],
            refs=[
                "size",
                "local",
                "default",
                "knn48",
                "rolling",
                "asked",
                "direct",
                "paid",
                "late",
                "all_ceiling",
                "active_ceiling",
            ],
            cells=rebuilt,
        ),
        "report",
    )
    print(
        "Verified nine sequences, all choices and every personal deficit from the original sensor records."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "folder", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify(args.har, args.folder, args.report)
