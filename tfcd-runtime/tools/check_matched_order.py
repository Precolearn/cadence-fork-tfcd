"""Reconstruct exact warm/test membership and a four-factor decomposition by subsets."""

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from check_first_risk import blocks, offers, trace, word
from check_validity import ROOT, require, sha


def mixed(draw, raw, labels):
    left = [draw, raw]
    common = set(draw[20:]) & set(raw[20:])
    require(
        set(draw) == set(raw) and len(common) + len(set(draw[:20]) | set(raw[:20])) == len(raw),
        "initial universe",
    )
    yield draw
    yield raw
    for s, o, c, k in product((0, 1), repeat=4):
        warm = sorted(left[s][:20], key=left[o].index)
        keys = [p for p in left[c] if p in common]
        byclass = {a: [p for p in left[k] if p in common and labels[p] == a][::-1] for a in (0, 1)}
        perm = warm + [byclass[labels[j]].pop() for j in keys]
        require(not any(byclass.values()) and len(set(perm)) == len(perm), "permutation")
        yield perm


def split_scores(n, wrong, diff):
    used = trace(n, diff, wrong, "first")
    start = diff & -diff
    fail = bool(start & ~wrong)
    wait = ((start << 5) - 1) & diff & ~used
    rest = diff & ~(wait | used)
    stopped = rest if fail else 0

    def net(k):
        return (wrong & k).bit_count() - (~wrong & k).bit_count()

    earned = used & ~start
    row = [
        net(diff),
        net(used),
        net(wait),
        net(stopped),
        net(rest ^ stopped),
        int(fail),
        int(bool(start & wrong)),
        (earned & wrong).bit_count(),
        (earned & ~wrong).bit_count(),
        int(bool(used)),
    ]
    require(row[0] == sum(row[1:5]), "partition")
    return row, used


def play(order, columns, keep, sha256):
    def pack(row):
        return int("".join(row[q] for q in reversed(order)), 2)

    y, *opts, knn = map(pack, columns)
    size = len(order) - 20
    changes = offers(len(order), y, opts)
    count = [((s ^ y) & 65535).bit_count() for s in opts]
    fixed = opts[count.index(min(count)) if count[0] > min(count) + 2 else 0] >> 20
    d, h = opts[0] >> 20, opts[1] >> 20
    truth = y >> 20
    errors = h ^ truth
    parts, taken = split_scores(size, errors, h ^ changes)
    locked, used = split_scores(size, errors, h ^ fixed)
    sha256.update(struct.pack("<" + "H" * (len(order) + 1), len(order), *order))
    for out in (truth, changes, taken ^ h, fixed, used ^ h):
        sha256.update(word(size, out))
    home = size - errors.bit_count()
    near = size - ((knn >> 20) ^ truth).bit_count()
    selected = sum(1 << i for i, j in enumerate(order[20:]) if j in keep)
    both = (taken & errors & selected).bit_count() - (taken & ~errors & selected).bit_count()
    full = [size, home, near, parts[0], parts[1], parts[1] - both, both, len(keep), parts[5]]
    return full, [size, home, size - (d ^ truth).bit_count(), near, *parts, *locked[:6]]


def shares(points):
    changes = []
    span = []
    for j in (8, 4, 2, 1):
        moves = {i: points[i | j] - points[i] for i in range(16) if not i & j}
        changes.append(sum(delta * (6 if i.bit_count() in (0, 3) else 2) for i, delta in moves.items()))
        span.extend((min(moves.values()), max(moves.values())))
    return changes + span


def merge(raw, test):
    a, b = raw.tolist()
    combos = test.tolist()
    summary = [
        b[4] - a[4],
        b[5] - a[5],
        (b[6] - combos[15][5]) - (a[6] - combos[0][5]),
        combos[15][5] - combos[0][5],
    ]
    return dict(
        before=[a, b],
        paired=combos,
        bridge=summary,
        shares=[shares([x[j] for x in combos]) for j in (5, 4, 9, 15)],
    )


def empty():
    return np.zeros((2, 9), int), np.zeros((16, 20), int)


def reconstruct(rows, paired, owners, totals):
    mark = hashlib.sha256()
    all_people = defaultdict(empty)
    for i, (src, row) in enumerate(rows):
        people = row["person"]
        truth = row["truth"]
        for owner in sorted(set(people)):
            ordered = sorted([k for k, p in enumerate(people) if p == owner], key=src.__getitem__)
            distinct = []
            for k in ordered:
                if not distinct or src[k] not in paired or src[k] != src[distinct[-1]] + 1:
                    distinct.append(k)
            for kind, raw in (("all", ordered), ("unique", distinct)):
                cases = list(mixed(sorted(raw), raw, list(map(int, truth))))
                common = set(cases[2][20:])
                for model in ("native", "dual64"):
                    key = model + "/" + kind
                    info = row["paths"][model]
                    banks = list(info["banks"])
                    columns = [
                        truth,
                        banks.pop(info["end"]),
                        row["refs"]["recent24"],
                        *banks,
                        row["refs"]["knn48"],
                    ]
                    mark.update(bytes([i, owner]))
                    result = [play(x, columns, common, mark) for x in cases]
                    for before, table in (all_people[key], owners[key, owner], totals[key]):
                        before += [a for a, _ in result[:2]]
                        table += [b for _, b in result[2:]]
    return dict(trace=mark.hexdigest(), groups={k: merge(*v) for k, v in all_people.items()})


def verify(har, folder, path):
    saved = json.loads(path.read_bytes())
    totals = defaultdict(empty)
    owners = defaultdict(empty)
    checked = {}
    for label, rows, paired in blocks(har, folder):
        rebuilt = reconstruct(rows, paired, owners, totals)
        require(rebuilt == saved["cells"][label], label)
        checked[label] = rebuilt
        print(label, flush=True)
    require(
        saved
        == dict(
            schema="tfcd.matched-order.v1",
            parent=sha(ROOT / "research/evidence/first-risk.json"),
            protocol=sha(ROOT / "research/MATCHED_ORDER_PROTOCOL.md"),
            har=sha(har),
            ledger=sha(folder / "contexts.gz"),
            fields=[
                "n",
                "home",
                "default",
                "knn",
                "rolling",
                "net",
                "waiting",
                "stopped",
                "empty",
                "failed",
                "first_win",
                "won",
                "lost",
                "attempted",
                "frozen",
                "frozen_net",
                "frozen_wait",
                "frozen_stop",
                "frozen_empty",
                "frozen_failed",
            ],
            old=["n", "home", "knn", "raw", "net", "excluded", "retained", "retained_n", "failed"],
            factors=["warm_set", "warm_order", "class_order", "within"],
            metrics=["net", "rolling", "failed", "frozen_net"],
            cells=checked,
            totals={k: merge(*v) for k, v in totals.items()},
            people={k + "/" + str(owner): merge(*v) for (k, owner), v in owners.items()},
        ),
        "study",
    )
    print("Verified all memberships, permutations, individual paths and shares.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    verify(args.har, args.folder, args.report)
