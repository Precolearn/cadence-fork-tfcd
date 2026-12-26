"""Report which lies were observable before crediting an alert. No shadow corrections."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from reported_pass_eval import INPUT, PLAN, RULES, alerts, exact, verify

ANCHOR_FIELDS = [
    "one_negative",
    "both_negative",
    "positive",
    "fresh",
    "one_hit",
    "both_hit",
    "zero16",
    "zero32",
]
COUNTS = ["cases", "checks", "arrived", "lies", "clean", "unseen", "pending", "observed"]
TIMES = [
    "signal",
    "no_lie",
    "before_lie",
    "no_proof",
    "timely8",
    "timely16",
    "timely32",
    "after32",
    "missed",
]
WORLDS = ["fixed", "stay_partial", "masked", "stuck", "aware"]


def inputs(lines):
    tables = {r["world"]: r for r in map(json.loads, lines)}
    demand(len(tables) == 8, "world coverage")
    f, m = tables["fixed"], tables["masked"]
    w = f["warm"]
    cut = m["changes"][0] - w
    n = len(f["local"]) - w

    def ok(row, k):
        return bytes(a == b for a, b in zip(row["local"][w:], row[k][w:], strict=True))

    good = ok(f, "truth")
    reversed_ok = ok(m, "truth")
    demand(
        f["local"] == m["local"]
        and ok(m, "reported") == good
        and 0 < cut < n
        and good[:cut] == reversed_ok[:cut]
        and all(a != b for a, b in zip(good[cut:], reversed_ok[cut:], strict=True)),
        "twins",
    )
    stable = ok(tables["stay_partial"], "truth")
    stuck = good[:cut] + bytes([1]) * (n - cut)
    return f"{f['data']}/{f['arm']}", [(good, good), (stable, stable), (reversed_ok, good), (good, stuck)]


def prepare(pair, step, phase):
    right, said = pair
    paid = range(phase, len(right), step)
    arrived = range(phase, len(right) - 4, step)
    false = [i for i, (a, b) in enumerate(zip(right, said, strict=True)) if a != b]
    first = false[0] if false else -1
    checked = [t for t in paid if right[t] != said[t]]
    proof = checked[0] + 5 if checked and checked[0] < len(right) - 4 else -1
    counts = [
        1,
        len(paid),
        len(arrived),
        len(false),
        int(not false),
        int(bool(false and not checked)),
        int(bool(checked and proof < 0)),
        int(proof >= 0),
    ]
    base = bytes(4 * said[t] + 3 * (1 - right[t]) for t in arrived)
    return base, first, proof, counts


def summarize(out, signal, lie, proof):
    if signal < 0:
        out[8] += lie >= 0
        return
    out[0] += 1
    if lie < 0:
        out[1] += 1
    elif signal < lie:
        out[2] += 1
    elif proof < 0 or signal < proof:
        out[3] += 1
    else:
        for i, length in enumerate((8, 16, 32), 4):
            out[i] += signal - lie < length
        out[7] += signal - lie >= 32


def errors(u, p, rho, block):
    a, b, common = u.T
    return (
        np.repeat(2 * (a < 100 * p) + (np.where(common < 1000 * rho, a, b) < 100 * p), block)
        .astype("u1")
        .tobytes()
    )


def collect(book, stamp, j, group, pairs, step, repeat):
    phase = j % step
    rng = np.random.default_rng([261226131, j, step, repeat])
    draws = rng.integers(10000, size=(120, 3))
    truth, bad = pairs[3]
    aware = bytes(a if t % step == phase else b for t, (a, b) in enumerate(zip(truth, bad, strict=True)))
    audit = [prepare(x, step, phase) for x in [*pairs, (truth, aware)]]
    demand(audit[4][0] == audit[0][0] and audit[4][2] < 0, "unseen changes")
    for p, rho in itertools.product((1, 5), (0, 3, 6, 10)):
        flips = errors(draws, p, rho, repeat)
        tag = f"{group}/{step}/{repeat}/{p}/{rho}"
        for k, (base, lie, proof, den) in enumerate(audit):
            key = f"{tag}/{WORLDS[k]}"
            if key not in book:
                book[key] = [
                    [0] * len(COUNTS),
                    [0] * len(ANCHOR_FIELDS),
                    *[[0] * len(TIMES) for _ in RULES],
                ]
            row = book[key]
            sequence = bytes(v ^ flips[i] for i, v in enumerate(base))
            ticks, observed = alerts(p, rho, repeat, den[1], sequence)
            if k == 0:
                prior = (sequence, ticks)
            if k == 4:
                demand(prior == (sequence, ticks), "observable prefix")
            stamp.update(sequence)
            stamp.update(bytes(t + 1 for t in ticks))
            for dst, source in zip(row[:2], (den, observed), strict=True):
                for a, v in enumerate(source):
                    dst[a] += v
            for val, t in zip(row[2:], ticks, strict=True):
                signal = -1 if t < 0 else phase + step * t + 5
                summarize(val, signal, lie, proof)


def decisions(groups):
    tests = {}
    for key, rows in groups.items():
        _, _, _, block, _, _, scene = key.split("/")
        if scene == "aware":
            continue
        for r in ("P", "F") if block == "4" else ("P",):
            name = f"{r}/{block}"
            record = tests.setdefault(name, dict(false=[0, 0], power=[0, 0], joint=[0, 0]))
            v = rows[2 + RULES.index(r)]
            total = rows[0][0]

            def add(label, ok, record=record):
                record[label][1] += 1
                record[label][0] += int(ok)

            if scene in ("fixed", "stay_partial"):
                add("false", 50 * v[0] <= total)
            else:
                eligible = total - rows[0][4]
                add("power", eligible > 0 and 4 * v[6] >= 3 * eligible)
                add("joint", v[6] >= rows[2 + RULES.index("J")][6])
    return tests


def score(path):
    verify(path)
    book = {}
    stamp = hashlib.sha256()
    with path.open("rb") as stream:
        for j in range(2208):
            group, pairs = inputs(list(itertools.islice(stream, 8)))
            for step in (1, 4):
                for repeat in (1, 4):
                    collect(book, stamp, j, group, pairs, step, repeat)
            if j % 256 == 255:
                print(j + 1, flush=True)
        demand(not stream.readline() and len(book) == 1280, "cases")
    tests = decisions(book)
    print(tests)
    return dict(
        schema="tfcd.reported-pass.v1",
        protocol=PLAN,
        events=INPUT,
        rules=RULES,
        clock=TIMES,
        anchors=ANCHOR_FIELDS,
        counts=COUNTS,
        trace=stamp.hexdigest(),
        groups=book,
        exact=exact(),
        tests=tests,
        advance=all(x == y for t in tests.values() for x, y in t.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    save(a.result, score(a.events))
