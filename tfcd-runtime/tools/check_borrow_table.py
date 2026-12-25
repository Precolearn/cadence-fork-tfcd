"""Rebuild the new HAR trajectories and visit every lookup table by a one-bit change."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_recipient import reconstruct, recount
from check_validity import ROOT, require, sha

LOCK = "598db44d6955800d7896dbaac836660f3283f253e2b64380284d23f015983726"
SOURCE = "8a905f09599edae8d15951d1b4865a1eb0f2bbfdb96a74b8a9f3ab52c58596f6"
COLUMNS = ["passed", "nonnegative", "gain", "used", "person16", "lowest", "aligned"]
MARKS = {"H": 0, "CH": 65535, "direction": 65280, "actor": 43690, "donor": 52428, "local48": 61680}


def counts(data):
    totals = np.zeros((16, 191), dtype=np.int32)
    matched = defaultdict(lambda: [[0, 0] for _ in range(16)])
    for row in data:
        _, side, rep, model, start, world, when, high, low, p, y, a, h, c, m, k, n, past, d = row
        require(
            h != c and set([a, h, c, m, k, y]) == {0, 1} and 0 < p <= 30 and p % 2 != side,
            "candidate bits",
        )
        require(60 <= 256 * high + low < 680 and model < 20 and rep in range(9, 81), "step")
        require(n <= 8 and past <= 16 and d <= 16 and world < 4 and when <= 2 and start < 2, "episode")
        key = int(f"{int(d > 8)}{int(k != h)}{int(m != h)}{int(a != h)}", 2)
        cell = (side * 2 + start) * 8 + ((rep - 9) // 3) % 8
        delta = 1 if y != h else -1
        totals[key, cell * 5 + world] += delta
        if world == 3:
            if when == 1:
                totals[key, cell * 5 + 4] += delta
            totals[key, 159 + p] += delta
            totals[key, 190] += 1
            matched[cell, p, when][key][int(y == h)] += 1
    surplus = [Fraction() for _ in range(16)]
    for bucket in matched.values():
        wins, losses = map(sum, zip(*bucket, strict=True))
        for j, (w, z) in enumerate(bucket):
            if w + z:
                surplus[j] += Fraction(2 * (w * (losses - z) - z * (wins - w)), wins + losses)
    return totals, surplus


def gray(data, edges):
    scale = lcm(*(v.denominator for v in edges))
    inc = [int(v * scale) for v in edges]
    ledger = np.empty((65536, 191), dtype="<i4")
    value = np.zeros(191, dtype=np.int32)
    previous = running = 0
    advantages = [0] * 65536
    for number in range(65536):
        current = number ^ (number >> 1)
        if number:
            mask = current ^ previous
            j = mask.bit_length() - 1
            if current & mask:
                value += data[j]
                running += inc[j]
            else:
                value -= data[j]
                running -= inc[j]
        advantages[current] = running
        ledger[current] = value
        previous = current
    sign = hashlib.sha256(ledger.tobytes())
    sign.update(str(scale).encode())
    for v in advantages:
        sign.update(b" " + str(v).encode())
    sign.update(b"\n")
    return ledger, advantages, scale, sign.hexdigest()


def necessary(data):
    order = [i for i in range(160) if i % 5 != 4] + list(range(160, 190))
    keys = list(range(16))
    steps = []
    while keys:
        for ix, j in enumerate(order):
            vals = [int(data[k, j]) for k in keys]
            if max(vals) <= 0 and min(vals) < 0:
                forbidden = [k for k in keys if data[k, j] < 0]
                steps.append([ix, forbidden])
                keys = [k for k in keys if k not in forbidden]
                break
        else:
            break
    upper = sum(max(0, int(data[k, 3:160:5].sum())) for k in keys)
    return dict(eliminated=steps, remaining=keys, upper=upper)


def evaluate(data, edges, number):
    scores, surplus, scale, trace = gray(data, edges)
    passed = np.zeros(65536, int)
    for j in range(0, 160, 5):
        nonnegative = np.all(scores[:, j : j + 4] >= 0, axis=1)
        passed += nonnegative & (scores[:, j + 4] >= 1)
    wins = scores[:, 3:160:5].sum(1)
    people = scores[:, 160:190]
    safe = (people >= 0).sum(1)
    require(np.array_equal(wins, people.sum(1)), "persons mismatch")
    used = scores[:, 190]
    if number is None:
        number = max(range(65536), key=lambda i: (passed[i], safe[i], wins[i], -used[i], -i))
    number = int(number)

    def detail(i):
        row = scores[i]
        diff = Fraction(surplus[i], scale)
        vector = [
            passed[i],
            safe[i],
            wins[i],
            used[i],
            row[175],
            min(people[i]),
            sum(map(int, row[4:160:5])),
        ]
        return dict(
            mask=i,
            summary=list(map(int, vector)),
            people=people[i].tolist(),
            by_cell=row[:160].reshape(32, 5).tolist(),
            above=[diff.numerator, diff.denominator],
        )

    good = {i for i in range(65536) if passed[i] == 32}
    none_lost = {i for i in good if safe[i] == 30}
    best = {i for i in none_lost if wins[i] >= wins[65535]}
    qualified = {i for i in best if surplus[i] > 0}

    def view(base):
        sizes = [len(base)] + [len(base & s) for s in (good, none_lost, best, qualified)]
        maximum = max((int(wins[i]) for i in base & none_lost), default=None)
        return dict(counts=sizes, best=max(int(passed[i]) for i in base), ceiling=maximum)

    controls = {k: detail(v) for k, v in {**MARKS, "frozen": number}.items()}
    coarse = {i for i in range(65536) if i >> 8 == i & 255}
    result = dict(
        trace=trace,
        controls=controls,
        all=view(set(range(65536))),
        coarse=view(coarse),
        veto=necessary(data),
        passed=number in qualified,
    )
    return number, result, qualified


def groups(old, new):
    parts = defaultdict(list)
    for token in [old, new]:
        require(len(token) % 19 == 0, "incomplete record")
        for k in range(0, len(token), 19):
            row = token[k : k + 19]
            parts[row[0], (row[2] - 9) // 24].append(row)
    return parts


def history(previous):
    f = ROOT / "research/evidence/recipient.json"
    require(sha(f) == SOURCE and sha(ROOT / "research/BORROW_TABLE_PROTOCOL.md") == LOCK, "commitment")
    ref = json.loads(f.read_bytes())
    with gzip.open(previous, "rb") as stream:
        old = stream.read(19 * 38641 + 1)
    require(len(old) == 19 * 38641 and hashlib.sha256(old).hexdigest() == ref["disputes"], "input")
    require(recount(old) == ref["views"], "old totals")
    return old, ref["har"]


def check(old, fresh):
    parts = groups(old, fresh)
    layouts = {}
    trained = {}
    for arm, name in enumerate(("native", "dual64")):
        number = None
        stages = {}
        sets = []
        for j, stage in enumerate(("fit", "repeat", "new")):
            number, info, eligible = evaluate(*counts(parts[arm, j]), number)
            stages[stage] = info
            sets.append(eligible)
            if j == 0:
                trained[name] = dict(
                    table=number, trace=info["trace"], summary=info["controls"]["frozen"]["summary"]
                )
            print("Checked", name, stage, number, info["all"]["counts"], flush=True)
        layouts[name] = dict(
            table=number,
            stages=stages,
            intersection=len(set.intersection(*sets)),
            passed=stages["new"]["passed"],
        )
    proof = dict(protocol=LOCK, source=SOURCE, selected=trained)
    raw = (json.dumps(proof, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    return layouts, hashlib.sha256(raw).hexdigest()


def verify(previous, har, report, archive):
    old, source = history(previous)
    require(sha(har) == source, "HAR")
    with TemporaryDirectory() as tmp:
        fresh, trace = reconstruct(Path(tmp), har, range(57, 81))
    if archive is not None:
        with gzip.open(archive, "rb") as stream:
            require(stream.read(len(fresh) + 1) == fresh, "new positions")
    layouts, training = check(old, fresh)
    record = dict(
        schema="tfcd.borrow-table.v1",
        protocol=LOCK,
        recipient=SOURCE,
        har=source,
        selection=training,
        ticks=10444800,
        streams=15360,
        events=len(fresh) // 19,
        disputes=hashlib.sha256(fresh).hexdigest(),
        trace=trace,
        fields=COLUMNS,
        layouts=layouts,
    )
    require(record == json.loads(report.read_bytes()), "different lookup table study")
    print("Matched 393,216 tables and", len(fresh) // 19, "new disagreements.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("archive", type=Path, nargs="?")
    args = cli.parse_args()
    verify(args.previous, args.har, args.report, args.archive)
