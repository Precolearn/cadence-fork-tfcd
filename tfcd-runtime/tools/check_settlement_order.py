"""Cross-check settlements with bit sets, event time and raw sensor positions."""

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_first_risk import blocks, word
from check_matched_order import mixed
from check_validity import ROOT, require, sha


def select(visible, errors):
    ranks = [(z & visible).bit_count() for z in errors]
    return 0 if ranks[0] - min(ranks) < 3 else ranks.index(min(ranks))


def proposals(n, y, banks, knn):
    errors = [v ^ y for v in banks]
    fixed = select(65535, errors)
    schemes = [banks[fixed], 0, 0, 0, 0, knn]
    waiting = 0
    for j in range(20, n):
        prefix = (1 << (j - 4)) - 1
        recent = 65535 << (j - 20)
        best = select(prefix, errors)
        last = select(recent, errors)
        pos = y & prefix
        neg = prefix ^ pos
        ordinary = weighted = 1
        if pos and neg:
            ordinary = best
            u, v = pos.bit_count(), neg.bit_count()
            metric = [((q & pos).bit_count() * v + (q & neg).bit_count() * u) * (j - 4) for q in errors]
            weighted = 0 if metric[0] < min(metric) + 6 * u * v else metric.index(min(metric))
        else:
            waiting += 1
        for col, candidate in enumerate([best, last, ordinary, weighted], 1):
            schemes[col] |= banks[candidate] & (1 << j)
    return [q >> 20 for q in schemes], waiting


def actions(diff, wrong, delay, retry):
    left = diff
    first = diff & -diff
    moves = 0
    minimum = 0
    while left:
        bit = left & -left
        left -= bit
        if bit != first:
            seen = (1 << max(0, bit.bit_length() - delay)) - 1
            if not (seen & first) or not (retry or first & wrong):
                continue
            wins = (moves & ~first & seen & wrong).bit_count()
            if moves.bit_count() >= 2 + 2 * wins:
                continue
        moves |= bit
        minimum = min(minimum, 2 * (moves & wrong).bit_count() - moves.bit_count())
    return moves, minimum


def simulate(diff, wrong, n, stamp):
    def grade(bits):
        stamp.update(
            bytes(1 + a - b for a, b in zip(word(n, bits & wrong), word(n, bits & ~wrong), strict=True))
        )
        return 2 * (bits & wrong).bit_count() - bits.bit_count()

    value = [grade(diff)]
    low = []
    count = 0
    for j in range(4):
        taken, worst = actions(diff, wrong, 1 if j > 1 else 5, j % 2)
        value.append(grade(taken))
        low.append(worst)
        if j == 0:
            count = taken.bit_count()
        require(worst >= -1 - j % 2, "prefix")
    d, e, f, g = value[1:]
    return [
        *value,
        int(bool(diff & -diff & ~wrong)),
        int(bool(diff)),
        *map(lambda a: int(a < 0), value[1:]),
        int(low[1] < -1),
        int(low[3] < -1),
        int(g + d > e + f),
        int(g + d < e + f),
        int(g != d == e == f),
        count,
    ]


def path(seq, columns, sign):
    def pack(code):
        return sum((code[p] == "1") << j for j, p in enumerate(seq))

    y, *opts, knn = map(pack, columns)
    n = len(seq)
    sign.update(struct.pack("<" + "H" * (n + 1), n, *seq))
    sign.update(word(n, y))
    views, wait = proposals(n, y, opts, knn)
    home = opts[1] >> 20
    wrong = (opts[1] ^ y) >> 20
    counts = [
        1,
        n - 20,
        n - 20 - wrong.bit_count(),
        n - 20 - ((knn ^ y) >> 20).bit_count(),
        int(y & 65535 in (0, 65535)),
        int(y & 1048575 in (0, 1048575)),
        wait,
    ]
    return counts + [q for forecasts in views for q in simulate(home ^ forecasts, wrong, n - 20, sign)]


def empty():
    return np.zeros((6, 109), dtype=int)


def as_dict(view):
    return {
        key: [dict(base=r[:7].tolist(), scores=r[7:].reshape(6, 17).tolist()) for r in block]
        for key, block in view.items()
    }


def reconstruct(rows, paired, totals, people, support):
    mark = hashlib.sha256()
    counts = defaultdict(empty)
    for i, (src, row) in enumerate(rows):
        owners = row["person"]
        truth = row["truth"]
        for who in sorted(set(owners)):
            file = sorted([k for k, p in enumerate(owners) if p == who], key=src.__getitem__)
            selected = []
            for k in file:
                if not selected or src[k] not in paired or src[k] != src[selected[-1]] + 1:
                    selected.append(k)
            for kind, raw in (("all", file), ("unique", selected)):
                cases = list(mixed(sorted(raw), raw, list(map(int, truth))))
                take = [cases[k] for k in (0, 1, 2, 5, 14, 17)]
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
                    mark.update(bytes([i, who]))
                    for j, seq in enumerate(take):
                        data = path(seq, columns, mark)
                        counts[key][j] += data
                        people[key + "/" + str(who)][j] += data
                        totals[key][j] += data
                        support[key + ("/single" if data[4] else "/both")][j] += data
    return dict(trace=mark.hexdigest(), groups=as_dict(counts))


def verify(har, folder, path):
    ref = json.loads(path.read_bytes())
    totals = defaultdict(empty)
    people = defaultdict(empty)
    support = defaultdict(empty)
    cells = {}
    for label, rows, paired in blocks(har, folder):
        cells[label] = reconstruct(rows, paired, totals, people, support)
        require(cells[label] == ref["cells"][label], label)
        print(label, flush=True)
    require(
        ref
        == dict(
            schema="tfcd.settlement-order.v1",
            protocol=sha(ROOT / "research/SETTLEMENT_ORDER_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/matched-order.json"),
            har=sha(har),
            ledger=sha(folder / "contexts.gz"),
            methods=["locked", "history", "recent", "covered", "balanced", "knn"],
            panels=["draw", "file", "dd", "df", "fd", "ff"],
            fields=[
                "raw",
                "normal",
                "retry",
                "fast",
                "both",
                "first_loss",
                "attempted",
                "behind",
                "retry_behind",
                "fast_behind",
                "both_behind",
                "retry_minus_two",
                "both_minus_two",
                "interaction_up",
                "interaction_down",
                "only_joint",
                "actions",
            ],
            base=["people", "size", "home", "knn", "single16", "single20", "waiting"],
            cells=cells,
            people=as_dict(people),
            totals=as_dict(totals),
            coverage=as_dict(support),
        ),
        "report",
    )
    print("Verified matched support, six proposals, paid actions, prefixes and joint contrasts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
