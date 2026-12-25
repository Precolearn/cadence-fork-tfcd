"""Recompute selected rewards and all prior balances directly from step arrays."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from check_paired_receipt import split_rows
from check_realized_reserve import WORLD, source
from check_validity import ROOT, require, sha

FIELDS = [
    "offers",
    "take",
    "win",
    "gain",
    "active",
    "all_fixed",
    "all_actual",
    "all_unknown",
    "all_possible",
    "all_strict",
    "own_fixed",
    "own_actual",
    "own_unknown",
    "own_possible",
    "own_strict",
]
FIELDS += [n + "_low" for n in FIELDS[5:]]


def act(steps, people, shown, own, d, mode):
    loans = np.zeros(len(shown), dtype=bool)
    clock = np.arange(len(shown))
    for i in steps:
        ids = clock[60:i]
        if own:
            ids = ids[people[ids] == people[i]]
        c = loans[ids]
        won = (shown[ids] != c) & (ids + d <= i)
        if mode == "fixed":
            # 133 units of fixed requirement, including the new round.
            src = np.where(c, won * 200, 140)
            worst = int(np.max(src * c, initial=0))
            allow = int(src.sum()) - worst >= 133 * (len(ids) + 1)
        else:
            costs = c.astype(int) * 190
            plus = np.where(c, 390 if mode == "opposite" else 200, 10) * won
            allow = int(plus.sum() - np.max(plus, initial=0)) >= 190 + int(costs.sum())
        loans[i] = allow
    return loans


def floors(loan, actual, reported, who):
    actions = loan[60:]
    truth = actual[60:]
    won = truth != actions
    outcome = reported[60:] != actions
    nominal = np.where(actions, 200 * won, 140) - 133
    exact = won * 200 - truth * 190
    without = won * 200 - (truth | actions) * 190
    positive = outcome * np.where(actions, 200, 10)
    possible = positive - 190 * actions
    gap = won.astype(int) - truth
    entries = np.stack((nominal, exact, without, possible, gap))

    def minimum(data, success):
        path = np.cumsum(data, axis=1)
        path[3] -= np.maximum.accumulate(success)
        return np.min(path, axis=1, initial=0)

    low = minimum(entries, positive)
    own = np.zeros(5, dtype=int)
    for person in set(who[loan]):
        ids = who[60:] == person
        own = np.minimum(own, minimum(entries[:, ids], positive[ids]))
    return [int(v) for v in np.concatenate((low, own))]


def summary(data, size, target, own, lag, mode):
    totals = {name: [0] * len(FIELDS) for name in WORLD}
    raw = hashlib.sha256()
    grid = Counter()
    persons = Counter()
    margin = Fraction()
    for w, _, options, people, truth, seen in data:
        steps = [i for _, i, _, _ in options]
        loan = act(steps, people, seen, own, lag, mode)
        raw.update(loan[steps].astype("u1").tobytes())
        wins = int(np.count_nonzero(loan & ~truth))
        n = int(loan.sum())
        minima = floors(loan, truth, seen, people) if n else [0] * 10
        details = [len(steps), n, wins, 2 * wins - n, int(n > 0), *(int(k < 0) for k in minima), *minima]
        cells = totals[WORLD[w]]
        for j, a in enumerate(details):
            cells[j] = min(cells[j], a) if j >= 15 else cells[j] + a
        for _, i, _, event in options:
            if loan[i]:
                score = event[5]
                grid[event[1], w] += score
                if w == 3:
                    persons[int(people[i])] += score
                    margin += event[6]
                    if event[3] == 1:
                        grid[event[1], 4] += score
    by_person = [persons[i] for i in range(1, size + 1)]
    cells = [grid[j // 5, j % 5] for j in range(160)]
    passed = 32 - len({j // 5 for j, x in enumerate(cells) if x < int(j % 5 == 4)})
    meets = passed == 32 and totals["return"][3] >= target and min(by_person) >= 0 and margin > 0
    return dict(
        worlds=totals,
        cells=cells,
        personal=by_person,
        good=passed,
        over=[margin.numerator, margin.denominator],
        score=meets,
        passed=meets and min(x[-1] for x in totals.values()) >= 0,
        moves=raw.hexdigest(),
    )


def examples():
    bad = Fraction()
    for k in range(20):
        chance = Fraction(comb(19, k) * 7**k * 3 ** (19 - k), 10**19)
        for h in (0, 1):
            for c in (0, 1):
                if (k + c) * 20 < (k + h) * 19:
                    bad += chance * Fraction(7 if h else 3, 10) * Fraction(4 if c else 1, 5)
    require(19 * 140 - 20 * 133 == 0 and 18 * 140 - 19 * 133 < 0, "constant first")
    start = {
        f"{int(h)}-{m}": (20 if m == "fixed" else 24 if h else None)
        for m in ["fixed", "chosen", "opposite"]
        for h in (False, True)
    }
    # 39 H successes, then two reported C successes and two C losses.
    # One C success is false. Either all H won or H lost the other C win.
    return dict(
        first=start,
        binary=[bad.numerator, bad.denominator],
        constant=0,
        next=[40 * 200 - 190 * n for n in (43, 42)],
    )


def verify(qualified, wires, report):
    root = ROOT / "research"
    ref = root / "evidence/qualified-check.json"
    ledger = json.loads(ref.read_bytes())["trace"]
    meta = json.loads((wires / "meta.json").read_bytes())
    saved = json.loads(report.read_bytes())
    plan = sha(root / "DEFAULT_VALUE_PROTOCOL.md")
    prior = root / "evidence/realized-reserve.json"
    require(
        json.loads(prior.read_bytes())["trace"] == meta
        and json.loads((qualified / "trace.json").read_bytes()) == ledger
        and meta["log"] == sha(ref)
        and set(meta["panels"]) == set(ledger["trials"]),
        "bindings",
    )
    pages = {}
    for tag, info in ledger["trials"].items():
        print(tag, flush=True)
        with gzip.open(wires / (tag + ".gz")) as f:
            wire = f.read(5222401)
        require(
            len(wire) == 5222400 and hashlib.sha256(wire).hexdigest() == meta["panels"][tag]["truth"],
            "history",
        )
        with gzip.open(qualified / (tag + ".bin.gz")) as f:
            log = f.read(19 * info["events"] + 1)
        require(
            len(log) == 19 * info["events"] and hashlib.sha256(log).hexdigest() == info["disputes"],
            "logs",
        )
        pages[tag] = {}
        for arm, rows in split_rows(log):
            target, events = source(rows, wire, info)
            methods = {}
            for scope in ("all", "own"):
                for lag in (1, 4, 8):
                    for mode in ("chosen", "opposite", "fixed"):
                        label = f"{scope}-{lag}-{mode}"
                        result = summary(events, info["population"], target, scope == "own", lag, mode)
                        require(
                            result == saved["panels"][tag][arm]["methods"][label], f"{tag} {arm} {label}"
                        )
                        methods[label] = result
            pages[tag][arm] = dict(required=target, active=len(events), methods=methods)
    require(
        saved
        == dict(
            schema="tfcd.default-value.v1",
            protocol=plan,
            parent=sha(prior),
            log=sha(ref),
            fields=FIELDS,
            primary="own-4-chosen",
            examples=examples(),
            panels=pages,
        ),
        "aggregate",
    )
    print("Verified budgets, binary counterexample and per-person prior actions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qualified", "wires", "report"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
