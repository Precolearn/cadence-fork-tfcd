"""A paired test of intervention, language transfer and a deliberately hidden change in wiring."""

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from tfcd.artifacts import digest
from tfcd.measurement import POLICIES, Sample, lesson, probe, vocabulary
from tfcd.probes import CHALLENGE, CHECK, MENU, NAMES, NOISE, PASSIVE, STEPS, identify, interpret
from tfcd.rig import WORDS, Pair, Rig
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/PROBE_PROTOCOL.md"
PAIRS = list(itertools.combinations(WORDS, 2))


def measure(prediction, rig, seed, idx):
    observed = rig.observe(CHALLENGE, seed, idx).x
    truth = rig.observe(CHALLENGE, seed, idx, noisy=False).x
    dispute = prediction.first_dispute(observed[: CHECK + 1])
    later = prediction.first_dispute(observed)
    n_inside = sum(v.covers(y, 1e-9) for v, y in zip(prediction.bounds[1:], truth[1:], strict=True))
    outside = sum(
        not v.covers(y, NOISE + 1e-9)
        for v, y in zip(prediction.bounds[CHECK + 1 :], observed[CHECK + 1 :], strict=True)
    )
    error = np.asarray(prediction.central[CHECK + 1 :]) - observed[CHECK + 1 :]
    return [
        dispute,
        later,
        n_inside,
        outside,
        float(error @ error),
        max(v.width for v in prediction.bounds[1:]),
    ]


def contains(estimate, rig):
    return all(
        b.covers(v, 1e-9)
        for b, v in zip(estimate.parts(), (rig.storage, rig.drive, rig.leak, rig.delay), strict=True)
    )


def trial(seed, mode):
    pair = Pair(seed)
    samples = lesson(pair, mode)
    book = vocabulary(samples)
    readings = [book.base, *book.changed, book.new_device]
    apparatus = [pair.cart, *(pair.source(w) for w in WORDS), pair.circuit]
    truth = []
    for item, rig in zip(readings, apparatus, strict=True):
        if item.estimate is None:
            truth.append(None)
        else:
            truth.append(
                [contains(item.estimate, rig), max(v.width / v.mid for v in item.estimate.parts()[:3])]
            )
    recovered = vocabulary(tuple(Sample.read(s.save()) for s in samples))
    ensure(recovered == book, "memory reconstruction")
    learned = []
    for w in WORDS:
        meaning = recovered.meaning(w)
        actual = pair.effects[w]
        learned.append(
            None
            if meaning is None
            else [
                meaning.axis,
                actual.axis,
                meaning.axis == actual.axis and meaning.amount.covers(actual.amount, 1e-9),
            ]
        )
    combo = pair.cart.apply((pair.effects[WORDS[0]], pair.effects[WORDS[1]]))
    conflict = probe(combo, seed, 6, mode)
    bad = interpret(book.base.estimate, conflict.solve().estimate)
    rows = []
    for i, words in enumerate(PAIRS):
        prediction = recovered.predict(words)
        if prediction is None:
            rows.append(None)
        else:
            rows.append(
                [measure(prediction, pair.target(words, swap), seed, 20 + i) for swap in (False, True)]
            )
    return dict(
        seed=seed,
        probes=[v.selected for v in samples] + [conflict.selected],
        status=[v.status for v in readings],
        truth=truth,
        learned=learned,
        bad_accepted=bad is not None,
        checks=rows,
    )


def symmetry(seed):
    pair = Pair(seed)
    r = pair.cart
    two = Rig(2 * r.storage, 2 * r.drive, 2 * r.leak, r.delay, False)
    for p in [PASSIVE, *[k for k in MENU if not any(k.known)]]:
        x = r.observe(p, seed, 0)
        y = two.observe(p, seed, 0)
        ensure(x == y and identify(x).estimate is None, "unidentifiable scale guessed")
    return max(
        abs(a - b)
        for a, b in zip(r.observe(MENU[1], seed, 0).x, two.observe(MENU[1], seed, 0).x, strict=True)
    )


def branch(rows, i):
    values = [record[i] for row in rows for record in row["checks"] if record is not None]
    accepted = [v for v in values if v[0] is None]
    n = len(values)
    rmse = [math.sqrt(v[4] / (STEPS - CHECK)) for v in values]
    return dict(
        answered=n,
        refused=len(rows) * len(PAIRS) - n,
        withdrawn=n - len(accepted),
        retained=len(accepted),
        passed=sum(not v[3] and v[4] <= (STEPS - CHECK) * 0.02**2 for v in accepted),
        late=sum(v[1] is not None for v in accepted),
        covered=sum(v[2] for v in values),
        mean_rmse=math.fsum(rmse) / n if n else None,
        worst_rmse=max(rmse, default=None),
        max_width=max((v[5] for v in values), default=None),
        width_mean=math.fsum(v[5] for v in values) / n if n else None,
    )


def aggregate(rows):
    truth = [v for item in rows for v in item["truth"] if v is not None]
    learned = [v for item in rows for v in item["learned"] if v is not None]
    widths = [v[1] for v in truth]
    return dict(
        correct=sum(v[2] for v in learned),
        unknown=4 * len(rows) - len(learned),
        wrong=sum(not v[2] for v in learned),
        resolved=len(truth),
        inside=sum(v[0] for v in truth),
        ambiguous=6 * len(rows) - len(truth),
        relative_width=math.fsum(widths) / len(widths) if widths else None,
        largest=max(widths, default=None),
        false_meaning=sum(r["bad_accepted"] for r in rows),
        choices=dict(sorted(Counter(str(v) for item in rows for v in item["probes"]).items())),
        compatible=branch(rows, 0),
        permuted=branch(rows, 1),
    )


def audit(doc, pilot=False):
    seeds = range(8) if pilot else range(100, 300)
    ensure(
        doc["schema"] == "tfcd.probe.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["pilot"] is pilot
        and set(doc["trials"]) == set(POLICIES)
        and doc["effort"] == [32] * len(MENU)
        and doc["steps"] == 40
        and len(doc["separation"]) == len(seeds)
        and min(doc["separation"]) > 2 * NOISE,
        "wrong protocol",
    )
    for mode, records in doc["trials"].items():
        for row, seed in zip(records, seeds, strict=True):
            ensure(
                row["seed"] == seed
                and len(row["probes"]) == 7
                and len(row["truth"]) == 6
                and len(row["learned"]) == 4
                and len(row["checks"]) == 6
                and type(row["bad_accepted"]) is bool,
                "bad sample size",
            )
            for p in row["probes"]:
                ensure(p is None or (type(p) is int and 0 <= p < len(MENU)), "invalid probe")
                if mode in ("motor", "reference"):
                    ensure(p == int(mode == "reference"), "fixed policy changed")
            for fact, status in zip(row["truth"], row["status"], strict=True):
                ensure((fact is not None) == (status == "resolved"), "missing estimate")
                if fact is not None:
                    ensure(type(fact[0]) is bool and 0 <= fact[1] < 100, "bad interval")
            for v in row["learned"]:
                if v is not None:
                    ensure(
                        v[0] in NAMES
                        and v[1] in NAMES
                        and type(v[2]) is bool
                        and (v[0] == v[1] or not v[2]),
                        "invalid word",
                    )
            for k, (a, b) in enumerate(PAIRS):
                values = row["checks"][k]
                if values is None:
                    continue
                ensure(
                    row["learned"][WORDS.index(a)]
                    and row["learned"][WORDS.index(b)]
                    and row["truth"][-1]
                    and len(values) == 2
                    and values[0][5] == values[1][5],
                    "transfer without learning",
                )
                for early, late, cover, outside, e, width in values:
                    ensure(
                        0 <= cover <= STEPS
                        and 0 <= outside <= STEPS - CHECK
                        and math.isfinite(e)
                        and math.isfinite(width)
                        and e >= 0
                        and width >= 0
                        and (late is None or 1 <= late <= STEPS)
                        and early == (late if late is not None and late <= CHECK else None)
                        and (late is not None or not outside)
                        and (late is None or early is not None or outside > 0),
                        "invalid test evidence",
                    )
        ensure(doc["totals"][mode] == aggregate(records), "changed probe totals")
    ensure(not doc["totals"]["motor"]["resolved"], "estimated an unobserved scale")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds = range(8) if args.pilot else range(100, 300)
    separation = [symmetry(s) for s in seeds]
    runs = {}
    totals = {}
    for mode in POLICIES:
        runs[mode] = [trial(s, mode) for s in seeds]
        totals[mode] = aggregate(runs[mode])
        print(mode, totals[mode], flush=True)
    doc = dict(
        schema="tfcd.probe.v1",
        protocol=digest(PROTOCOL),
        pilot=args.pilot,
        separation=separation,
        effort=[p.effort for p in MENU],
        steps=STEPS,
        trials=runs,
        totals=totals,
    )
    audit(doc, pilot=args.pilot)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
