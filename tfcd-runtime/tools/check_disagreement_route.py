"""Rebuild issued rewards, online choices and all paired totals with independent state rules."""

import argparse
import gzip
import hashlib
import json
import struct
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from check_context_lock import check
from check_disagreement_replay import ORDERS, PLAN

from tfcd.artifacts import digest

NAMES = (
    "A",
    "K48",
    "K96",
    "H",
    "two",
    "last",
    "two_free",
    "last_free",
    "all_cap",
    "start_a",
    "blind",
    "mixture",
)
SPANS = (("original", 200), ("follow", 64), ("stress", 512), ("fresh", 256))
RATIOS = ((Q(3, 4), Q(1, 2), Q(1, 4)), (Q(5, 4), Q(3, 2), Q(7, 4)))


def choices(mode, a, k, y):
    active = mode in ("start_a", "blind", "all_cap")
    limit = mode not in {"two_free", "last_free"}
    fast = mode.startswith("last")
    target = 1 if fast else 2
    need = target
    available = 1
    changes = spent = denied = minimum = last_flip = 0
    enabled = 0
    evidence = (Q(0),) * 3
    record = bytearray()
    for i, (left, right, actual) in enumerate(zip(a, k, y, strict=True), 1):
        check(left != right, "agreement")
        sent = active and (available > 0 or not limit)
        chosen = left if sent else right
        record.append(3 if sent else int(active))
        earned = chosen == actual
        # A's own reward is observable even when K was issued, and conversely.
        a_won = earned if sent else not earned
        check(a_won == (left == actual), "receipt")
        if sent:
            spent += 1
            available += 1 if earned else -1
        elif active:
            denied += 1
        minimum = min(minimum, available - 1)
        check(not limit or available >= 0, "prefix")
        if mode == "blind":
            changes += 1
            active = i % 2 == 0
        elif mode != "all_cap":
            challenger = a_won != active
            need = min(target, need - 1 if challenger else need + 1)
            if mode == "mixture":
                evidence = tuple(
                    (score + 1) * scale for score, scale in zip(evidence, RATIOS[challenger], strict=True)
                )
                decided = sum(evidence) >= 3 * (20 if active else (40 << enabled))
            else:
                decided = need == 0
            if decided:
                active = not active
                changes += 1
                last_flip = i
                enabled += int(active)
                evidence = (Q(0),) * 3
                need = target
    win = available - 1
    return record, [
        win,
        minimum,
        changes,
        spent,
        denied,
        int(limit and available == 0),
        int(active),
        target - need,
        len(a) - last_flip,
    ]


def comparison(block, trace):
    a, k, wide, h, y = block[:, 60:].tolist()
    diff = [j for j in range(620) if a[j] != k[j]]
    left, right, target = ([stream[j] for j in diff] for stream in (a, k, y))
    kscore = sum(v == u for v, u in zip(k, y, strict=True))
    row = [sum(v == u for v, u in zip(stream, y, strict=True)) - kscore for stream in (a, k, wide, h)]
    win = sum(v == u for v, u in zip(left, target, strict=True))
    joint = 620 - kscore - win
    counters = [kscore, len(diff), joint, int(not diff), win]
    trace.update(len(diff).to_bytes(2, "little"))
    records = []
    for name in NAMES[4:]:
        policy, state = choices(name, left, right, target)
        trace.update(policy)
        trace.update(struct.pack("<9i", *state))
        row.append(state[0])
        records.append(state)
    chance = Q(records[0][3], len(diff) or 1) * (win - (len(diff) - win))
    return row, counters, records, chance


def summary(group, seeds):
    scores = []
    people = []
    n = [0] * 5
    details = [[0] * 9 for _ in range(8)]
    blind = Q(0)
    for history in group:
        totals = [0] * 12
        for v, c, d, q in history:
            people.append(v)
            totals = [x + y for x, y in zip(totals, v, strict=True)]
            n = [x + y for x, y in zip(n, c, strict=True)]
            for final, stats in zip(details, d, strict=True):
                for k, x in enumerate(stats):
                    final[k] = min(final[k], x) if k == 1 else final[k] + x
            blind += q
        scores.append(totals)
    table = {}
    for j, key in enumerate(NAMES):
        vals = [entry[j] for entry in scores]
        table[key] = [
            sum(vals),
            min(vals),
            seeds[vals.index(min(vals))],
            sum(s < 0 for s in vals),
            min(s[j] for s in people),
        ]
    t = table["two"]
    extra = t[0] - blind
    delta = {k: t[0] - table[k][0] for k in ("A", "blind", "last", "all_cap")}
    return dict(
        totals=table,
        details=details,
        inputs=n,
        groups=scores,
        against=delta,
        blind=[blind.numerator, blind.denominator],
        excess=[extra.numerator, extra.denominator],
        floor=all(entry[4] >= 0 for entry in scores) and details[0][1] >= -1,
        value=all(t[0] > table[k][0] for k in ["all_cap", "last", "blind"]) and extra > 0,
    )


def verify(folder, report):
    information = json.loads((folder / "groups.json").read_bytes())
    archive = folder / "proposals.gz"
    check(digest(archive) == information["archive"] and information["starts"] == ORDERS, "archive")
    panels = {}
    trace = hashlib.sha256()
    start = 0
    with gzip.open(archive, "rb") as file:
        for title, n in SPANS:
            groups = {"fixed": [], "reversing": []}
            for j in range(n):
                raw = file.read(17000)
                check(len(raw) == 17000, "missing")
                bits = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(40, 5, 680)
                for w, destination in enumerate(groups.values()):
                    destination.append([comparison(item, trace) for item in bits[w::2]])
                if j % 64 == 63:
                    print(title, j + 1, flush=True)
            panels[title] = {
                key: summary(group, ORDERS[start : start + n]) for key, group in groups.items()
            }
            start += n
        check(not file.read(1), "extra")
    expected = dict(
        schema="tfcd.disagreement-route.v1",
        protocol=digest(PLAN),
        tape=information,
        order=list(NAMES),
        fields=[
            "gain",
            "floor",
            "switches",
            "used",
            "blocked",
            "exhausted",
            "next_a",
            "last_vote",
            "segment",
        ],
        counts=["control", "different", "both_wrong", "no_vote", "A_only"],
        trace=trace.hexdigest(),
        panels=panels,
    )
    check(expected == json.loads(report.read_bytes()), "choices and accounting")
    print(
        "Verified all 8 choices on",
        sum(p["inputs"][1] for panel in panels.values() for p in panel.values()),
        "disagreements by rational replay.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
