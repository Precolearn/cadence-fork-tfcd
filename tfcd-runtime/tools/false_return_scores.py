"""Flip every delayed ordinary report and reselect the proposal before charging it."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from first_risk_scores import sequences, source
from frozen_forecasts import FIRST, ROOT, inputs

from tfcd.artifacts import digest

PLAN = "78322ec20eb1bff0ccd51a1ded1526b2efdc7fbcd6688a3dbd52e53162e07323"
PARENT = "8d3b27f7d6f2b081018f003d76f0ed8ab76e03d2352ff02c47763bcfe827d1d0"
FLOOR = {
    "first": 1,
    "line": 1,
    "safe": 1,
    "two": 2,
    "review": 1,
    "positive": 1,
    "pre": 0,
    "mixed": 1,
    "pair": 0,
    "naive": 0,
}
RAW = ("first", "line", "naive")
BEFORE = ("pre", "mixed", "pair", "naive")
FIELDS = [
    "clean",
    "worst",
    "below",
    "beyond",
    "floor",
    "clean_checks",
    "max_checks",
    "clean_changes",
    "min_changes",
    "max_drop",
    "unused_drop",
]


def packed(values):
    return sum(b << i for i, b in enumerate(values))


def proposals(y, options):
    """Row zero is clean, row i+1 has ordinary return i reversed."""
    n = len(y)
    predictions = np.asarray(options, dtype=np.int16)
    observed = np.broadcast_to(y, (n + 1, n)).copy()
    j = np.arange(n)
    observed[j + 1, j] ^= 1
    costs = np.cumsum(predictions[None, :, :] != observed[:, None, :], axis=2, dtype=np.int16)[
        :, :, FIRST - 5 : n - 5
    ]
    ranks = costs.argmin(axis=1)
    winners = np.where(costs[:, 0, :] > costs.min(axis=1) + 2, ranks, 0)
    bits = predictions[winners, j[FIRST:]]
    return [int.from_bytes(row, "little") for row in np.packbits(bits, axis=1, bitorder="little")]


def decide(n, gaps, reported, confirm, method):
    """confirm(bit) may be called only on a paid question, at the specified time."""
    first = gaps & -gaps
    taken = paid = checked = corrected = 0
    after = method in ("review", "positive")
    due = first << 5 if after else 0
    while gaps or (due and due < (1 << n)):
        bit = gaps & -gaps
        if due and (not gaps or due <= bit):
            if method == "review" or reported & first:
                checked = first
                if confirm(first):
                    corrected = first
            due = 0
            if not gaps:
                break
        gaps ^= bit
        if bit == first and method in BEFORE:
            paid |= bit
            if confirm(bit):
                corrected |= bit
            continue
        known = (bit >> 4) - 1 if bit >= 32 else 0
        ordinary = taken & ~checked
        wins = (reported & ordinary & known).bit_count()
        available = (
            FLOOR[method]
            + corrected.bit_count()
            - (checked & ~corrected).bit_count()
            + 2 * wins
            - ordinary.bit_count()
        )
        if method == "first" and taken:
            available -= 1
        if method not in RAW and wins and not (known & (paid | checked) & (reported ^ corrected)):
            available -= 2
        if available >= 1:
            taken |= bit
        elif method == "pair" and paid.bit_count() < 2:
            paid |= bit
            if confirm(bit):
                corrected |= bit
    action = taken | (paid & corrected)
    return action, paid, checked


def value(take, err):
    score = low = 0
    while take:
        bit = take & -take
        take ^= bit
        score += 1 if err & bit else -1
        low = min(low, score)
    return score, low


def run(y, opts, knn, identity, stamp):
    n = len(y) - FIRST
    width = (n + 7) // 8
    actual = packed(y[FIRST:])
    h = packed(opts[1][FIRST:])
    error = h ^ actual
    local = n - error.bit_count()
    offers = proposals(y, opts)
    clean = {}
    original = {}
    rows = {}
    counts = Counter(
        size=n, home=local, knn48=n - (packed(knn[FIRST:]) ^ actual).bit_count(), cases=len(offers)
    )
    witness = {}

    def pack(value):
        return value.to_bytes(width, "little")

    stamp.update(bytes([*identity, n]))
    for index, c in enumerate(offers):
        flip = (1 << (index - FIRST - 1)) if index > FIRST else 0
        received = error ^ flip
        stamp.update(pack(c))
        counts["changed"] += c != offers[0]
        counts["altered"] += (c ^ offers[0]).bit_count()
        if index:
            stable = (1 << max(0, index + 4 - FIRST)) - 1
            demand(not (c ^ offers[0]) & stable, "early offer")
        for name, limit in FLOOR.items():
            action, pre, review = decide(n, c ^ h, received, error.__and__, name)
            stamp.update(pack(action) + pack(pre) + pack(review))
            diff, low = value(action, error)
            tickets = (pre | review).bit_count()
            total = local + diff
            changes = action.bit_count()
            if index == 0:
                clean[name] = total
                original[name] = (action, pre, review)
                rows[name] = [total, total, 0, 0, 0, tickets, tickets, changes, changes, 0, 0]
            else:
                moves, tags, retro = original[name]
                demand(not ((moves ^ action) | (tags ^ pre)) & stable, "early action")
                demand(not ((retro ^ review) << 5) & stable, "early check")
            r = rows[name]
            r[1] = min(r[1], total)
            r[2] |= int(low < 0)
            r[3] |= int(low < -limit)
            r[4] = min(r[4], low)
            r[6] = max(r[6], tickets)
            r[8] = min(r[8], changes)
            r[9] = max(r[9], clean[name] - total)
            if index and not flip & original[name][0]:
                r[10] = max(r[10], clean[name] - total)
                if name == "safe" and clean[name] > total and "safe" not in witness:
                    witness[name] = [*identity, index - 1, clean[name], total]
                if (
                    name == "first"
                    and clean[name] > total
                    and (
                        "first" not in witness
                        or clean[name] - total > witness["first"][3] - witness["first"][4]
                    )
                ):
                    witness[name] = [*identity, index - 1, clean[name], total]
            if name == "safe":
                demand(changes <= 1, "second exposure")
            if name not in RAW:
                demand(low >= -limit, "false guarantee")
            if (name == "first" and low < -2) or (name in ("line", "naive") and low < -limit - 2):
                raise ValueError("lost more than one bad receipt permits")
    return rows, counts, witness


def score(har, folder):
    study = ROOT / "research"
    prior = study / "evidence/first-risk.json"
    demand(digest(study / "FALSE_RETURN_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "protocol")
    parent = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    data = source(har)
    cells = {}
    for label, rows in groups.items():
        entries = {}
        marks = {}
        for tag, model, i, who, y, opts, knn in sequences(data, rows, label):
            if not tag.startswith("full/"):
                continue
            k = model + "/" + tag[5:]
            if k not in entries:
                marks[k] = hashlib.sha256()
                entries[k] = dict(
                    info=Counter(), methods={name: [0] * len(FIELDS) for name in FLOOR}, examples={}
                )
            entry = entries[k]
            stats, totals, witness = run(y, opts, knn, (i, who), marks[k])
            entry["info"].update(totals)
            for name, case in witness.items():
                previous = entry["examples"].get(name)
                if previous is None or case[3] - case[4] > previous[3] - previous[4]:
                    entry["examples"][name] = case
            for name, values in stats.items():
                arr = entry["methods"][name]
                for j, x in enumerate(values):
                    if j == 4:
                        arr[j] = min(arr[j], x)
                    elif j >= 9:
                        arr[j] = max(arr[j], x)
                    else:
                        arr[j] += x
        for key, entry in entries.items():
            model, order = key.split("/")
            previous = parent["cells"][label][model]["full/" + order]
            info = entry["info"]
            demand(
                [info["size"], info["home"], info["knn48"]] == [previous["ref"][j] for j in (0, 1, 3)],
                "people",
            )
            for name, reference in (("first", "first"), ("line", "line"), ("safe", "once")):
                demand(
                    entry["methods"][name][0] == previous["policies"]["rolling-" + reference][0],
                    "clean policy",
                )
            demand(entry["methods"]["naive"][0] == previous["ref"][7], "clean query")
            entry["trace"] = marks[key].hexdigest()
        cells[label] = entries
        print(label, entries["native/file"]["methods"]["safe"], flush=True)
    return dict(
        schema="tfcd.false-return.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=parent["ledger"],
        har=digest(har),
        primary="safe",
        allowances=FLOOR,
        fields=FIELDS,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.output, score(args.har, args.folder))
