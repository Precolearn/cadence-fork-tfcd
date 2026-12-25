"""Compare a constant default reward with binary feedback on selected actions."""

import argparse
import gzip
import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from fault_eval import demand
from realized_reserve_scores import ARMS, LOG, ROOT, WORLDS, partition, read_part, trials

from tfcd.artifacts import digest, write

PLAN = "5879288801d9da4034143de54409cafbe8f25af6ff4b781bae4e378c1abae2da"
PRIOR = "efc9625b51a3d981b7564ba1ec4efe6001fe23d2815b449095be81d33986ff9f"
MAIN = "own-4-chosen"
FLOORS = ("fixed", "actual", "unknown", "possible", "strict")
NAMES = tuple(f"{prefix}_{m}" for prefix in ("all", "own") for m in FLOORS)
FIELDS = ("offers", "take", "win", "gain", "active", *NAMES, *(key + "_low" for key in NAMES))
DELAYS = (1, 4, 8)


def credit(kind, n, k, h, c):
    """Lower bound after n actions, k loans, h and c settled positive replies."""
    demand(0 <= c <= k <= n and 0 <= h <= n - k, "receipt counts")
    if kind == "fixed":
        return 7 * (n - k) - 133 * k + 200 * max(0, c - 1)
    demand(kind in ("chosen", "opposite"), "baseline")
    pay = 200 if kind == "chosen" else 390
    return 10 * h - 190 * k + pay * c - (pay if c else 10 if h else 0)


def plan(rows, individual, d, kind):
    previous = defaultdict(list)
    mask = bytearray()
    cost = 133 if kind == "fixed" else 190
    for t, person, stats, reply, _, _ in rows:
        key = person if individual else 0
        visits = previous[key]
        n, _, _, ready = stats[int(individual)]
        k = h = c = 0
        for prior, attempt, success in visits:
            k += attempt
            if prior <= t - d and success:
                c += attempt
                h += 1 - attempt
        h += ready[d]
        take = int(credit(kind, n, k, h, c) >= cost)
        mask.append(take)
        visits.append((t, take, int(bool(reply) != bool(take))))
    return bytes(mask)


def prepare(times, ids, people, actual, shown):
    # Only outside the offers is it known in advance that H was selected.
    candidates = set(times)
    settled = [i for i in range(60, times[-1]) if i not in candidates and shown[i]]
    people_times = {}

    def rank(t, who, slots):
        stay, all_ticks, correct = slots
        n = t - 60 if who is None else bisect_right(all_ticks, t - 1)
        return (
            n,
            bisect_right(correct, t - 1),
            bisect_right(stay, t - 1),
            {d: bisect_right(stay, t - d) for d in DELAYS},
        )

    all_rows = (settled, [], [i for i in range(60, times[-1]) if i not in candidates and actual[i]])
    for p in {int(people[t]) for t in times}:
        indices = (np.flatnonzero(people[60 : times[-1] + 1] == p) + 60).tolist()
        background = [i for i in indices if i not in candidates]
        people_times[p] = (
            [i for i in background if shown[i]],
            indices,
            [i for i in background if actual[i]],
        )
    for t, i in zip(times, ids, strict=True):
        p = int(people[t])
        info = (rank(t, None, all_rows), rank(t, p, people_times[p]))
        yield t, p, info, int(shown[t]), int(actual[t]), i


def audit(rows, take):
    balances = defaultdict(lambda: [0, 0, 0, 0, 0])
    lows = [0] * len(NAMES)
    for (_t, owner, stats, reply, truth, _), a in zip(rows, take, strict=True):
        for own, key in enumerate((None, owner)):
            record = balances[key]
            record[0] += a
            record[1] += a * (1 - truth)
            record[2] += a * (1 - reply)
            record[3] += (1 - a) * truth
            record[4] += (1 - a) * reply
            if not a:
                continue
            n, real, seen, _ = stats[own]
            k, wins, c, local, h = record
            strict = 2 * wins - k
            unknown = 10 * (real + local) - 190 * k + 200 * wins
            lower = credit("chosen", n + 1, k, seen + h, c)
            fixed = 7 * (n + 1 - k) - 133 * k + 200 * wins
            demand(lower <= unknown, "domination")
            current = (fixed, unknown + 190 * wins, unknown, lower, strict)
            for j, v in enumerate(current, own * len(FLOORS)):
                lows[j] = min(lows[j], v)
    k, wins = balances[None][:2]
    return (len(take), k, wins, 2 * wins - k, int(k > 0), *(int(v < 0) for v in lows), *lows)


def measure(paths, part, size, goal, individual, d, kind):
    counters = [[0] * len(FIELDS) for w in WORLDS]
    cells = [0] * 160
    persons = [0] * size
    extra = 0
    movements = bytearray()
    for world, rows in paths:
        chosen = plan(rows, individual, d, kind)
        movements.extend(chosen)
        checks = audit(rows, chosen)
        shift = len(FLOORS) * int(individual)
        target = ["fixed", "possible", "actual"][("fixed", "chosen", "opposite").index(kind)]
        demand(checks[5 + shift + FLOORS.index(target)] == 0, "budget")
        for j, v in enumerate(checks):
            arr = counters[world]
            arr[j] = min(arr[j], v) if FIELDS[j].endswith("_low") else arr[j] + v
        for flag, (_, p, _, _, y, i) in zip(chosen, rows, strict=True):
            if flag:
                amount = 1 - 2 * y
                demand(amount == part["delta"][i] and p == part["p"][i], "labels")
                pos = 5 * int(part["group"][i])
                cells[pos + world] += amount
                if world == 3:
                    persons[p - 1] += amount
                    extra += int(part["extra"][i])
                    if part["aligned"][i]:
                        cells[pos + 4] += amount
    random = Fraction(extra, part["unit"])
    good = sum(min(cells[i : i + 4]) >= 0 and cells[i + 4] > 0 for i in range(0, 160, 5))
    ok = good == 32 and min(persons) >= 0 and sum(persons) >= goal and random > 0
    return dict(
        worlds=dict(zip(WORLDS, counters, strict=True)),
        cells=cells,
        personal=persons,
        good=good,
        over=[random.numerator, random.denominator],
        score=ok,
        passed=ok and not any(w[FIELDS.index("own_strict")] for w in counters),
        moves=hashlib.sha256(movements).hexdigest(),
    )


def example():
    chance = Fraction(7, 10) * Fraction(1, 5) * (1 - Fraction(7, 10) ** 19)
    start = {}
    for value in (0, 1):
        rows = list(
            prepare(
                list(range(60, 90)),
                list(range(30)),
                np.ones(90, dtype=int),
                np.full(90, value),
                np.full(90, value),
            )
        )
        for kind in ("fixed", "chosen", "opposite"):
            attempts = plan(rows, True, 4, kind)
            start[f"{value}-{kind}"] = 1 + attempts.index(1) if any(attempts) else None
    return dict(
        first=start,
        constant=0,
        binary=[chance.numerator, chance.denominator],
        next=[credit(kind, 43, 4, 39, 2) for kind in ("chosen", "opposite")],
    )


def score(qualified, wires):
    root = ROOT / "research"
    file = root / "evidence/qualified-check.json"
    ledger = json.loads(file.read_bytes())
    old = root / "evidence/realized-reserve.json"
    base = json.loads(old.read_bytes())
    meta = json.loads((wires / "meta.json").read_bytes())
    demand(
        digest(file) == LOG == meta["log"]
        and digest(old) == PRIOR
        and meta == base["trace"]
        and digest(root / "DEFAULT_VALUE_PROTOCOL.md") == PLAN
        and json.loads((qualified / "trace.json").read_bytes()) == ledger["trace"],
        "sources",
    )
    panels = {}
    for tag, info in ledger["trace"]["trials"].items():
        print(tag, flush=True)
        with gzip.open(wires / (tag + ".gz")) as f:
            body = f.read(5222401)
        demand(
            len(body) == 5222400 and hashlib.sha256(body).hexdigest() == meta["panels"][tag]["truth"],
            "wire",
        )
        wire = np.frombuffer(body, dtype="u1").reshape(2, 24, 20, 2, 4, 680)
        rows = read_part(qualified / (tag + ".bin.gz"), info)
        page = panels[tag] = {}
        for j, arm in enumerate(ARMS):
            part_rows = rows[rows[:, 0] == j]
            _, _, target, part = partition(part_rows)
            required = int(target[190])
            paths = [
                (w, list(prepare(*seq))) for w, _, *seq in trials(part_rows, part, wire, info["origin"])
            ]
            methods = {
                f"{scope}-{lag}-{kind}": measure(
                    paths, part, info["population"], required, scope == "own", lag, kind
                )
                for scope in ("own", "all")
                for lag in DELAYS
                for kind in ("fixed", "chosen", "opposite")
            }
            for scope, earlier in (("all", "relative"), ("own", "owner")):
                for lag, suffix in ((1, earlier), (8, "lag8" if scope == "all" else "owner8")):
                    demand(
                        base["panels"][tag][arm]["methods"][suffix]["moves"]
                        == methods[f"{scope}-{lag}-opposite"]["moves"],
                        "prior",
                    )
            page[arm] = dict(required=required, active=len(paths), methods=methods)
            print(arm, methods[MAIN]["worlds"]["return"][:5], flush=True)
    return dict(
        schema="tfcd.default-value.v1",
        protocol=PLAN,
        parent=PRIOR,
        log=LOG,
        fields=list(FIELDS),
        primary=MAIN,
        examples=example(),
        panels=panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("qualified", "wires", "out"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    demand(not args.out.exists(), "destination")
    write(args.out, score(args.qualified, args.wires))
