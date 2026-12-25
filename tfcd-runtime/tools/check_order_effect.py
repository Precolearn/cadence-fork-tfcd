"""Direct prefix sums, binary masks and recorded labels for the order controls."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from check_paired_receipt import split_rows
from check_validity import ROOT, require, sha
from check_weight_action import unit


def recover(ticks, sequence, cut=False):
    h = ch = False
    switches = 0
    first = None
    actions = []
    trough = 0
    fell = False
    for i, t in enumerate(ticks):
        if i and sequence[i - 1] != sequence[i]:
            switches += 1
        prior = sum((2 * sequence[j] - 1) * unit(ticks[j], 9) for j in range(i))
        chosen = int(prior > int(cut) * unit(t, 9))
        actions.append(chosen)
        trough += chosen * (2 * sequence[i] - 1)
        fell |= trough < 0
        a, b = direct(ticks, sequence, actions, t)
        if a > math.log(4):
            h = True
            if first is None:
                first = switches
        ch |= b > math.log(4)
    ah, bh = direct(ticks, sequence, actions, 679)
    return (
        switches,
        (h, ch, h and ch, a > math.log(4), b > math.log(4), ah > math.log(4), bh > math.log(4), fell),
        first,
        bytes(actions),
    )


def direct(times, correct, actions, until):
    sums = [0.0, 0.0]
    for j, take in enumerate(actions):
        weight = 0.9 ** (until - times[j])
        sums[1 - take] += weight * (2 * correct[j] - 1) * (1 - 2 * take)
    require(min(abs(v - math.log(4)) for v in sums) > 1e-10, "rounding")
    return sums


def scenario(ticks, bits):
    turns, flags, first, actions = recover(ticks, bits)
    return dict(
        switches=turns,
        flags=list(flags),
        first=first,
        actions=list(actions),
        wrong=sum(a != b for a, b in zip(actions, bits, strict=True)),
    )


def verify_order(when, labels, orig):
    n = len(when)
    tab = defaultdict(Counter)
    found = False
    for mask in range(2**n):
        if mask.bit_count() != sum(labels):
            continue
        trial = tuple((mask >> k) & 1 for k in range(n))
        switches, v, _, _ = recover(when, trial)
        tab[switches]["size"] += 1
        if labels == trial:
            found = True
            require(v == orig[1], "real path")
        for j, flag in enumerate(v):
            tab[switches][j] += int(flag)
    size = sum(v["size"] for v in tab.values())
    require(size == math.comb(n, sum(labels)) and found, "enumeration")
    averages = []
    for keys in [list(tab), [min(tab)], [max(tab)]]:
        all_orders = sum(tab[s]["size"] for s in keys)
        averages.append([Fraction(sum(tab[s][k] for s in keys), all_orders) for k in range(8)])
    target = orig[1][0]

    def agrees(i):
        return tab[i][0] if target else tab[i]["size"] - tab[i][0]

    less = [i for i in tab if i < orig[0]]
    more = [i for i in tab if i > orig[0]]

    def opposite(group):
        return any(agrees(i) != tab[i]["size"] for i in group)

    return (
        size,
        averages,
        [opposite(tab), any(map(agrees, less)), any(map(agrees, more)), opposite(less), opposite(more)],
    )


def recount(records, wire, info):
    start = info["draws"][0] - info["origin"]
    lengths = [0] * 14
    switches = [0] * 14
    first = [0] * 14
    obs = [0] * 8
    change = [[0] * 5 for _ in range(2)]
    total = target = 0
    expect = [[Fraction() for _ in range(8)] for _ in range(3)]
    controls = {k: [0] * 10 for k in ["original", "dense", "strict"]}
    all_moves = {k: bytearray() for k in controls}
    for code, group in groupby(records, key=lambda rec: rec[1:6]):
        side, rep, model, init, w = code
        offset = 680 * ((((side * 24 + rep - start) * 20 + model) * 2 + init) * 4 + w)
        rows = list(group)
        times = tuple(int.from_bytes(rec[7:9], "big") for rec in rows)
        require(sorted(set(times)) == list(times), "clock")
        tokens = [wire[offset + t] for t in times]
        for receipt, original in zip(tokens, rows, strict=True):
            require(
                receipt // 8 == original[9]
                and receipt % 2 == original[12]
                and receipt // 4 % 2 == original[10],
                "fallback answers",
            )
        labels = tuple(int(t % 2 != t // 2 % 2) for t in tokens)
        actual = tuple(int(t % 2 != t // 4 % 2) for t in tokens)
        raw = recover(times, labels)
        n, av, changes = verify_order(times, labels, raw)
        total += n
        lengths[len(times)] += 1
        switches[raw[0]] += 1
        if raw[2] is not None:
            first[raw[2]] += 1
        for k, b in enumerate(raw[1]):
            obs[k] += int(b)
        for m, flag in enumerate(changes):
            change[int(raw[1][0])][m] += int(flag)
        for i, row in enumerate(av):
            for j, value in enumerate(row):
                expect[i][j] += value
        if w == 3:
            target += 2 * sum(actual) - len(times)
        for name, answer in {
            "original": raw,
            "dense": recover(range(len(times)), labels),
            "strict": recover(times, labels, True),
        }.items():
            flip, flags, _, decisions = answer
            picked = sum(decisions)
            wins = errors = 0
            low = person = False
            owners = Counter()
            all_moves[name].extend(decisions)
            for token, key, z in zip(tokens, decisions, actual, strict=True):
                errors += int(key != z)
                if key:
                    wins += 2 * z - 1
                    owners[token // 8] += 2 * z - 1
                    low |= wins < 0
                    person |= min(owners.values()) < 0
            row = [
                1,
                picked,
                wins,
                wins * int(w == 3),
                int(low),
                int(person),
                int(flags[0]),
                int(flags[1]),
                flip,
                errors,
            ]
            controls[name] = [a + b for a, b in zip(controls[name], row, strict=True)]
    return dict(
        lengths=lengths,
        switches=switches,
        first=first,
        required=target,
        observed=obs,
        orders=total,
        change=change,
        controls=controls,
        moves={k: hashlib.sha256(v).hexdigest() for k, v in all_moves.items()},
        expected=[[[v.numerator, v.denominator] for v in row] for row in expect],
    )


def verify(qualified, wires, report):
    ev = ROOT / "research/evidence"
    log = ev / "qualified-check.json"
    full = ev / "realized-reserve.json"
    parent = ev / "weight-action.json"
    panels = {}
    ledger = json.loads(log.read_bytes())["trace"]
    meta = json.loads(full.read_bytes())["trace"]
    require(
        meta == json.loads((wires / "meta.json").read_bytes())
        and meta["log"] == sha(log)
        and ledger == json.loads((qualified / "trace.json").read_bytes()),
        "source metadata",
    )
    saved = json.loads(report.read_bytes())
    for name, trial in ledger["trials"].items():
        print(name, flush=True)
        with gzip.open(wires / (name + ".gz")) as f:
            wire = f.read(5222401)
        with gzip.open(qualified / (name + ".bin.gz")) as f:
            buf = f.read(19 * trial["events"] + 1)
        require(
            len(wire) == 5222400 and hashlib.sha256(wire).hexdigest() == meta["panels"][name]["truth"],
            "fallback",
        )
        require(
            len(buf) == 19 * trial["events"] and hashlib.sha256(buf).hexdigest() == trial["disputes"],
            "log",
        )
        panels[name] = {}
        for arm, records in split_rows(buf):
            stats = recount(records, wire, trial)
            require(stats == saved["panels"][name][arm], name + " " + arm)
            panels[name][arm] = stats
    examples = dict(
        once=scenario((0, 1, 7, 8), (1, 1, 0, 0)),
        apart=scenario([7 * j for j in range(42)], [1, 0] * 21),
        consecutive=scenario(range(42), [1, 0] * 21),
        alwaysC=scenario(range(42), [1] * 42),
        alwaysH=scenario(range(42), [0] * 42),
    )
    require(
        saved
        == dict(
            schema="tfcd.order-effect.v1",
            protocol=sha(ev.parent / "ORDER_EFFECT_PROTOCOL.md"),
            parent=sha(parent),
            log=sha(log),
            wire=sha(full),
            panels=panels,
            examples=examples,
            flags=["h", "ch", "both", "last_h", "last_ch", "end_h", "end_ch", "behind"],
            metrics=[
                "count",
                "take",
                "gain",
                "return_gain",
                "lost",
                "personal",
                "over_h",
                "over_ch",
                "flips",
                "mistakes",
            ],
            conditions=["all", "fewest", "most"],
            contrast=["either", "less_same", "more_same", "less_opposite", "more_opposite"],
        ),
        "receipt comparison",
    )
    print("Verified permutations, prefix excesses, endpoints, legacy decisions and examples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("qualified", "wires", "report"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
