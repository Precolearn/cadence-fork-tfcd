"""Rebuild test row identities, overlapping half windows, and all report corrections."""

import argparse
import gzip
import hashlib
import io
import json
import struct
from collections import defaultdict
from functools import cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from check_finite_risk import gate, priority
from check_validity import ROOT, require, sha
from check_vote_offset import DRAW

# The first dimension is an adversarial report. The second is a correction
# considered by the recipient, not a second adversarial report.
FLIPS = np.vstack([np.zeros(20, dtype=bool), np.eye(20, dtype=bool)])
MASK = FLIPS[:, None] ^ FLIPS[None, :]


def read(har):
    base = "UCI HAR Dataset/test/"
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as raw:

        def numbers(field):
            return np.array(list(map(int, raw.read(base + field + "_test.txt").split())))

        person = numbers("subject")
        labels = numbers("y")
        sensors = [
            np.fromstring(
                raw.read(base + "Inertial Signals/total_acc_" + axis + "_test.txt").decode("ascii"),
                sep=" ",
            ).reshape(len(person), 128)
            for axis in "xyz"
        ]
    halves = [
        (tuple(v[:64].tobytes() for v in triplet), tuple(v[64:].tobytes() for v in triplet))
        for triplet in zip(*sensors, strict=True)
    ]
    start = {pair[0]: t for t, pair in enumerate(halves)}
    finish = {pair[1]: t for t, pair in enumerate(halves)}
    require(
        len(start) == len(finish) == len(person)
        and all(start[h] == finish[h] + 1 for h in start.keys() & finish.keys()),
        "unique adjacent halves",
    )
    paired = {i for i in range(1, len(halves)) if halves[i - 1][1] == halves[i][0]}
    rank = np.cumsum(np.isin(labels, (4, 5))) - 1
    return person, labels, rank, paired


def positions(taken, paired):
    raw = sorted(taken, key=taken.get)
    separate = []
    for tick in raw:
        idx = taken[tick]
        if not separate or idx not in paired or idx != taken[separate[-1]] + 1:
            separate.append(tick)
    require(len(separate) >= 32, "independent coverage")
    head = sorted(taken)[:40]
    front = raw[:40]
    unique = separate[:32]
    ordered = sorted(head, key=taken.get)
    return {
        "same/draw": head,
        "same/file": ordered,
        "same/back": ordered[::-1],
        "early/draw": sorted(front),
        "early/file": front,
        "unique/draw": sorted(unique),
        "unique/file": unique,
    }


@cache
def allowed(n, m, k):
    cutoff = gate(n, m)[1]
    return np.array([priority(w, k) <= cutoff for w in range(k + 1)])


def check_choices(prefix, y, n, m):
    answers = prefix[: m + 1]
    corrected = (MASK ^ y).astype(np.int16)
    z = corrected.reshape(-1, 20)
    # Count actual correct 0 and 1 reports after every possible correction.
    zero = ((1 - z) @ (1 - answers.T)).reshape(21, 21, -1)
    one = (z @ answers.T).reshape(21, 21, -1)
    total = one + zero
    min_class = (zero >= zero[:, :, :1]) & (one >= one[:, :, :1])
    no_loss = np.all(min_class & (total > total[:, :, :1]), axis=1)
    present = (corrected.sum(2) > 0) & (corrected.sum(2) < 20)
    robust = no_loss & present.all(axis=1)[:, None]
    lead = total[:, 0, :] - total[:, 0, :1] >= 3
    finite = np.zeros_like(lead)
    for j in range(1, len(answers)):
        use = np.flatnonzero(answers[j] != answers[0])
        v = (corrected[:, 0, use] == answers[j, use]).sum(1)
        finite[:, j] = allowed(n, m, len(use))[v] & lead[:, j]
    require(not np.any(robust & ~lead), "strict correction")
    masks = np.stack([lead, finite, robust, robust & finite])
    masks[:, :, 0] = True
    return np.where(masks, total[:, 0], -1).argmax(2)


def features(order, targets, rows, paired):
    a = {rows[t] for t in order[:20]}
    b = {rows[t] for t in order[20:]}
    shared = sum(((i in a and i - 1 in b) or (i in b and i - 1 in a)) for i in (a | b) & paired)
    u, v = map(int, [sum(targets[:20]), sum(targets[20:])])
    n = len(b)
    return [
        n,
        min(u, 20 - u),
        min(v, n - v),
        u in (0, 20),
        v in (0, n),
        abs(u * n - v * 20),
        shared,
        u,
        v,
    ]


def check_block(block, seed, raw):
    persons, labels, rank, paired = raw
    totals = defaultdict(lambda: np.zeros((4, 11), int))
    meta = defaultdict(lambda: np.zeros(9, int))
    refs = defaultdict(lambda: np.zeros(4, int))
    receipt = hashlib.sha256()
    examples = {}
    arms = ["dual24", "dual64", "native", "original64"]
    for i, record in enumerate(block):
        gen = np.random.default_rng([seed + i + 200, 56])
        selected = np.hstack(
            [gen.choice(np.where(labels == k)[0], size=340, replace=False) for k in (4, 5)]
        )
        rows = gen.permutation(selected)
        require(
            persons[rows].tolist() == record["person"]
            and "".join(map(str, labels[rows] - 4)) == record["truth"],
            "subjects and classes",
        )
        options = {}
        for name in arms:
            model = record["paths"][name]
            values = list(model["banks"])
            default = values.pop(model["end"])
            vectors = [
                default,
                model["reads"]["local"],
                *values,
                record["refs"]["knn48"],
                record["refs"]["knn64"],
            ]
            options[name] = np.array([list(map(int, v)) for v in vectors], dtype=np.int16)
        for person in sorted(set(record["person"])):
            taken = {j: int(row) for j, row in enumerate(rows) if persons[row] == person}
            baseline = {}
            for tag, order in positions(taken, paired).items():
                target = labels[rows[order]] - 4
                meta[tag] += features(order, target, rows, paired)
                receipt.update(struct.pack("<" + "H" * len(order), *rank[rows[order]]))
                for family in arms:
                    matrix = options[family][:, order]
                    result = np.count_nonzero(matrix[:, 20:] == target[20:], axis=1)
                    refs[family, tag] += np.r_[result[:2], result[-2:]]
                    for key, m in (("all", len(matrix) - 3), ("local", 1)):
                        decisions = check_choices(matrix[:, :20], target[:20], len(order), m)
                        receipt.update(bytes(decisions.astype(np.uint8)))
                        base = result[0]
                        for rule, seq in enumerate(decisions):
                            best = int(seq[0])
                            clean = int(result[best])
                            low = int(min(result[seq]))
                            risk = low < base
                            if tag.endswith("/draw"):
                                baseline[family, key, rule] = risk
                            former = baseline[family, key, rule]
                            line = [
                                best != 0,
                                best == 1,
                                clean,
                                low,
                                clean > base,
                                clean < base,
                                risk,
                                max(0, base - low),
                                risk and not former,
                                former and not risk,
                                risk and former,
                            ]
                            totals[family, tag, key][rule] += line
                            if (
                                tag == "same/file"
                                and key == "all"
                                and rule == 2
                                and clean < base
                                and family not in examples
                            ):
                                examples[family] = dict(
                                    index=i,
                                    person=int(person),
                                    option=best,
                                    target="".join(map(str, target)),
                                    default="".join(map(str, matrix[0])),
                                    alternative="".join(map(str, matrix[best])),
                                )
    data = defaultdict(dict)
    for (name, tag), old in refs.items():
        result = {"references": old.tolist()}
        for family in ("all", "local"):
            entries = totals[name, tag, family].tolist()
            result[family] = entries
            result[family + "_pass"] = [bool(a[3] >= old[2] and not a[6]) for a in entries]
        data[name][tag] = result
    return dict(
        trace=receipt.hexdigest(),
        features={k: v.tolist() for k, v in meta.items()},
        examples=examples,
        cells=data,
    )


def verify(har, folder, report):
    path = folder / "contexts.gz"
    result = json.loads(report.read_bytes())
    src = read(har)
    tested = {}
    with gzip.open(path, "rt") as handle:
        for track, seed in DRAW.items():
            if track == "margin":
                continue
            for world in ("reversing", "fixed"):
                label = track + "/" + world
                block = [json.loads(next(handle)) for _ in range(20)]
                require(
                    all(
                        (v["track"], v["world"], v["index"]) == (track, world, i)
                        for i, v in enumerate(block)
                    ),
                    "history",
                )
                item = check_block(block, seed, src)
                for key, value in item.items():
                    require(result["cells"][label][key] == value, label + "/" + key)
                tested[label] = item
                print(label, flush=True)
        require(not handle.read(), "full ledger")
    require(
        result
        == dict(
            schema="tfcd.file-order.v1",
            protocol=sha(ROOT / "research/FILE_ORDER_PROTOCOL.md"),
            study=sha(ROOT / "research/evidence/finite-risk.json"),
            har=sha(har),
            ledger=sha(path),
            rules=["lead", "length", "both", "joint"],
            fields=[
                "changed",
                "chose_h",
                "clean",
                "worst",
                "improved",
                "hurt",
                "risk",
                "deficit",
                "new",
                "lost",
                "kept",
            ],
            features=[
                "size",
                "early_minority",
                "late_minority",
                "early_missing",
                "late_missing",
                "shift_numerator",
                "shared",
                "early_stand",
                "late_stand",
            ],
            references=["settled", "local", "knn48", "knn64"],
            cells=tested,
        ),
        "report",
    )
    print("Verified original rows, half windows and all 21 by 21 calibration reports.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
