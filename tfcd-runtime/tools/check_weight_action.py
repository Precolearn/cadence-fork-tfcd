"""Recover the action ledger using full H receipts and time-indexed weights."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from check_paired_receipt import split_rows
from check_query_cost import prepare
from check_validity import ROOT, require, sha

NAMES = ["clock", "last", "owner", "event", "seven", "timeout", "ch", "local", "float"]
WORLD = ["fixed", "fault", "lasting", "return"]
FIELDS = [
    "opportunities",
    "take",
    "correct",
    "gain",
    "low",
    "owner_low",
    "paths",
    "owner_paths",
    "negative_end",
]
COSTS = ["square_H", "square_CH", "random_H", "random_CH", "hard_H", "hard_CH"]


@lru_cache(maxsize=4096)
def unit(t, base):
    require(0 <= t < 680, "time")
    return base ** (679 - t) * (base + 1) ** t


def independent(sequence):
    # Rescale every past label to the same final time. Omitting the (positive)
    # common factor preserves the sign, including very old votes.
    total = event = eight = reset = 0
    previous = -1
    latest = False
    who = {}
    moves = []
    current = []
    for j, (tick, person, truth, seen) in enumerate(sequence):
        require(tick > previous and seen in (0, 1) and truth in (0, 1), "sequence")
        gap = tick - previous if j else 0
        if gap > 42:
            reset = 0
        weight = 1 / (1 + math.exp(-total / (2 * unit(tick, 9))))
        picks = [
            total > 0,
            latest,
            who.get(person, False),
            event > 0,
            eight > 0,
            reset > 0,
            True,
            False,
            weight > 0.5,
        ]
        moves.append((gap, picks))
        current.append((tick, weight, picks[0], seen, truth))
        previous = tick
        latest = who[person] = bool(seen)
        bump = 2 * seen - 1
        total += bump * unit(tick, 9)
        reset += bump * unit(tick, 9)
        eight += bump * unit(tick, 7)
        event += bump * unit(j, 9)
    return moves, current


def excess(records, index):
    # Discount losses back to each prefix directly, without a running margin.
    top = [0.0] * 6
    history = []
    for item in records:
        t, p, act = item[:3]
        y = item[index]
        q = 1 - p if y else p
        history.append((t, (q**2, q, int(act != y)), (y, 1 - y)))
        weights = [(9 ** (t - i) / 10 ** (t - i), loss, base) for i, loss, base in history]
        for k in range(6):
            score = math.fsum(f * (loss[k // 2] - base[k % 2]) for f, loss, base in weights)
            top[k] = max(top[k], score)
    return top


def example(n, space):
    actions, records = independent([(i * space, 1, 1 - i % 2, 1 - i % 2) for i in range(n)])
    correct = {
        name: sum(a[k] != bool(j % 2) for j, (_, a) in enumerate(actions)) for k, name in enumerate(NAMES)
    }
    return dict(wins=correct, micro=[round(v * 10**6) for v in excess(records, 3)])


def panel(rows, wire, meta):
    start, stop = meta["draws"]
    start -= meta["origin"]
    stop -= meta["origin"]
    data = prepare(rows, draws=range(start, stop + 1))
    required = sum(delta for _, _, w, _, _, delta, _ in data if w == 3)
    paths = defaultdict(list)
    for row, e in zip(rows, data, strict=True):
        paths[row[1:6]].append((int.from_bytes(row[7:9], "big"), row, e))
    diagnostics = Counter()
    gaps = []
    maximum = [[0.0] * 6 for _ in range(2)]
    violations = [[0] * 6 for _ in range(2)]
    ledgers = {name: [] for name in NAMES}
    for key, events in paths.items():
        side, rep, model, r, w = key
        begin = 680 * (w + 4 * r + 8 * model + 160 * (rep - start) + 3840 * side)
        seq = []
        for t, row, entry in events:
            code = wire[begin + t]
            require((code % 2, (code // 4) % 2, code // 8) == (row[12], row[10], row[9]), "receipt")
            received = int((code // 2) % 2 != code % 2)
            seq.append((t, row[9], int(entry[5] > 0), received))
        actions, records = independent(seq)
        if any(z != s for _, _, z, s in seq):
            rebuilt, _ = independent([(t, p, z, z) for t, p, z, _ in seq])
            diagnostics["bad_report_paths"] += 1
            diagnostics["changed"] += sum(
                a[0] != b[0] for (_, a), (_, b) in zip(actions, rebuilt, strict=True)
            )
        for gap, flags in actions:
            if flags[0]:
                diagnostics["oldest"] = max(diagnostics["oldest"], gap)
                diagnostics["after42"] += int(gap > 42)
            if flags[0] != flags[-1]:
                gaps.append(gap)
        estimates = excess(records, 3)
        truth = excess(records, 4) if any(z != s for _, _, z, s in seq) else estimates
        for i, cost in enumerate([estimates, truth]):
            for k, x in enumerate(cost):
                maximum[i][k] = max(maximum[i][k], x)
                violations[i][k] += int(x > math.log(4))
        for k, name in enumerate(NAMES):
            ledgers[name].append(
                (w, [(int(a[k]), e) for (_, a), (_, _, e) in zip(actions, events, strict=True)])
            )
    report = {}
    for i, name in enumerate(["reported", "actual"]):
        report[name] = dict(micro=[round(x * 10**6) for x in maximum[i]], above=violations[i])
    require(not any(report["reported"]["above"][:2]), "mixability")
    for key in ("bad_report_paths", "changed", "oldest", "after42"):
        report[key] = diagnostics[key]
    report.update(first_gap=min(gaps, default=None), float_ties=len(gaps))
    methods = {
        name: verify_method(streams, required, meta["population"]) for name, streams in ledgers.items()
    }
    return dict(paths=len(paths), events=len(rows), required=required, methods=methods, diagnostic=report)


def verify_method(streams, goal, size):
    signature = hashlib.sha256()
    matrix = Counter()
    recipient = Counter()
    extra = Fraction()
    periods = [[0, 0, 0] for _ in range(3)]
    totals = {name: [0] * 9 for name in WORLD}
    for world, moves in streams:
        out = totals[WORLD[world]]
        out[0] += len(moves)
        signature.update(bytes(a for a, _ in moves))
        per = Counter()
        bottom = indiv = 0
        for act, (_, group, w, phase, p, step, matched) in moves:
            require(world == w, "world")
            if world == 3:
                periods[phase][0] += 1
                periods[phase][1] += act
                periods[phase][2] += act * step
            if act:
                out[1] += 1
                out[2] += int(step == 1)
                per[p] += step
                bottom = min(bottom, sum(per.values()))
                indiv = min(indiv, per[p])
                matrix[group, w] += step
                if world == 3:
                    recipient[p] += step
                    extra += matched
                    if phase == 1:
                        matrix[group, 4] += step
        out[3] += sum(per.values())
        out[4] = min(out[4], bottom)
        out[5] = min(out[5], indiv)
        out[6] += int(bottom < 0)
        out[7] += int(indiv < 0)
        out[8] += int(sum(per.values()) < 0)
    cells = [matrix[k // 5, k % 5] for k in range(160)]
    good = 32 - len({k // 5 for k, x in enumerate(cells) if x < int(k % 5 == 4)})
    personal = [recipient[j] for j in range(size)]
    ok = good == 32 and extra > 0 and min(personal) >= 0 and sum(personal) >= goal
    return dict(
        worlds=totals,
        personal=personal,
        periods=periods,
        cells=cells,
        good=good,
        over=[extra.numerator, extra.denominator],
        score=ok,
        passed=ok and all(r[4] == r[5] == 0 for r in totals.values()),
        moves=signature.hexdigest(),
    )


def verify(qualified, wires, report):
    ev = ROOT / "research/evidence"
    log = ev / "qualified-check.json"
    full = ev / "realized-reserve.json"
    ledger = json.loads(log.read_bytes())["trace"]
    meta = json.loads(full.read_bytes())["trace"]
    require(
        json.loads((wires / "meta.json").read_bytes()) == meta
        and meta["log"] == sha(log)
        and json.loads((qualified / "trace.json").read_bytes()) == ledger,
        "provenance",
    )
    saved = json.loads(report.read_bytes())
    panels = {}
    for tag, trial in ledger["trials"].items():
        print(tag, flush=True)
        with gzip.open(wires / (tag + ".gz")) as f:
            body = f.read(5222401)
        with gzip.open(qualified / (tag + ".bin.gz")) as f:
            raw = f.read(19 * trial["events"] + 1)
        require(
            len(body) == 5222400 and hashlib.sha256(body).hexdigest() == meta["panels"][tag]["truth"],
            "local",
        )
        require(
            len(raw) == 19 * trial["events"] and hashlib.sha256(raw).hexdigest() == trial["disputes"],
            "offers",
        )
        panels[tag] = {}
        for arm, rows in split_rows(raw):
            answer = panel(rows, body, trial)
            ref = saved["panels"][tag][arm]
            require(answer["diagnostic"] == ref["diagnostic"], f"{tag} {arm} losses")
            for name, stats in answer["methods"].items():
                require(stats == ref["methods"][name], f"{tag} {arm} {name}")
            panels[tag][arm] = answer
    require(
        saved
        == dict(
            schema="tfcd.weight-action.v1",
            protocol=sha(ev.parent / "WEIGHT_ACTION_PROTOCOL.md"),
            parent=sha(ev / "reserve-model.json"),
            log=sha(log),
            wire=sha(full),
            primary="clock",
            fields=FIELDS,
            costs=COSTS,
            panels=panels,
            alternate=example(42, 1),
            spaced=example(4, 100),
        ),
        "report",
    )
    print("Verified time-indexed expert scores, actions and both sets of receipts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("qualified", "wires", "report"):
        parser.add_argument(label, type=Path)
    verify(**vars(parser.parse_args()))
