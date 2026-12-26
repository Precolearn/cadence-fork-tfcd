"""Compare the locked challenge with every other switch value; keep the first failure frozen."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from issued_outcome_scores import split_bits
from live_context_eval import train_data
from outage_diagnosis import diagnose, example
from switch_confirm_eval import CHOICE, STARTS, windows
from switch_outage_eval import (
    BAD,
    CONFIRM,
    CUTS,
    DESIGN,
    PARENT,
    PERSON,
    PHASE,
    PLAN,
    PREVIOUS,
    RANGE,
    shifted,
)
from switch_range_eval import HEADER, LOW, NOW, STOP, WIDTH
from switch_range_scores import blocks, clean_partitions, closed_gaps, paired, pick

from tfcd.artifacts import digest


def partition(now, allowed):
    excluded = [(a, b) for runs in now.values() for rows in runs.values() for a, b, d, _ in rows if d < 0]
    prior = []
    cursor = LOW
    for a, b in allowed:
        if cursor < a:
            prior.append((cursor, a))
        cursor = math.nextafter(b, math.inf)
    if cursor < STOP:
        prior.append((cursor, STOP))
    table = {}
    for s, r in now.items():
        table[s] = {}
        for w, rows in r.items():
            table[s][w] = [
                len(rows),
                min(v[2] for v in rows),
                max(v[2] for v in rows),
                pick(rows, CHOICE)[2],
            ]
    return dict(fresh=closed_gaps(excluded), both=closed_gaps(excluded + prior), by_order=table)


def challenge(raw, archive):
    cases = example(archive)
    _, x, y = shifted()
    reference = y[PERSON]
    hold = x[(PERSON + 10) % 20, :, :2].argmax(1)
    paths = np.frombuffer(raw, "u1").reshape(-1, WIDTH)
    points = (
        np.unpackbits(paths[:, HEADER.size :], axis=1, bitorder="little").astype(bool).reshape(-1, 7, 680)
    )
    headers = [HEADER.unpack_from(raw, k * WIDTH) for k in range(len(paths))]
    first, drop = windows(points[:, 0] == reference, CUTS)
    held = (points[:, 2] == hold).sum(1)
    failures = []
    clean = []
    for group in clean_partitions(headers, points[:, 1]):
        c = group[0][0]
        clean.append([*headers[c][1:], int(held[c])])
        positions = np.asarray([headers[r[0]][0] - 1 for r in group])
        for t in range(max(map(len, group))):
            rows = [seq[t % len(seq)] for seq in group]
            split_bits(points[rows], positions, PHASE, PERSON, reference, "matched")
        for seq in group:
            for k in seq:
                code, lo, hi = headers[k]
                if lo <= CHOICE < hi and code in (0, BAD + 1):
                    demand(np.array_equal(points[k], cases[int(code != 0)]), "locked challenge")
                if ((first[k] == 0) | (first[k] > 42) | (drop[k] != 0)).any() or held[k] < held[c]:
                    failures.append(
                        [lo, hi, code - 1, *first[k].tolist(), *drop[k].tolist(), int(held[k] - held[c])]
                    )
    return dict(
        count=len(paths),
        normal=clean,
        failures=failures,
        remaining=closed_gaps([(v[0], v[1]) for v in failures]),
    )


def score(folder, har, saved):
    demand(digest(CONFIRM) == PARENT and digest(DESIGN) == PLAN and digest(RANGE) == PREVIOUS, "scope")
    earlier = json.loads(RANGE.read_bytes())
    prior = json.loads(CONFIRM.read_bytes())
    tape = json.loads((folder / "segments.json").read_bytes())
    demand(
        tape
        == dict(
            schema="tfcd.switch-outage-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            previous=PREVIOUS,
            har=prior["har"],
            now=tape["now"],
            late=tape["late"],
        )
        and digest(har) == prior["har"],
        "controls",
    )
    inputs = train_data(har)[0][:2]
    now = {}
    for s, data in zip(STARTS, blocks(folder, "now", NOW.size, tape), strict=True):
        now[str(s)] = paired(s, inputs, prior["cells"][str(s)], data, anchors=[(CHOICE, 3)])
    margins = partition(now, earlier["allowed"]["joint48"])
    (raw,) = blocks(folder, "late", WIDTH, tape)
    late = challenge(raw, saved)
    joint = [
        [max(a, c), min(b, d)]
        for a, b in margins["both"]
        for c, d in late["remaining"]
        if max(a, c) <= min(b, d)
    ]
    print(margins["both"], late, joint, flush=True)
    return dict(
        schema="tfcd.switch-outage.v1",
        protocol=PLAN,
        tape=tape,
        margins=margins,
        late=late,
        admitted=joint,
        mechanism=diagnose(saved),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("saved", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har, args.saved))
