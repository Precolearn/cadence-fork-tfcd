"""Price each proposed loan in twentieths of an actual correct action."""

import argparse
import gzip
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np
from fault_eval import demand
from identity_cost_scores import cut
from qualified_check_scores import ARMS, members, partition, read_part
from realized_reserve_eval import LOG, PARENT, PLAN, ROOT, SHA, SOURCE

from tfcd.artifacts import digest, write

# initial whole points, proportional allowance in twentieths, lag, scope, fault budget
POLICIES = {
    "zero": (0, 0, 1, "all", 1),
    "one": (1, 0, 1, "all", 1),
    "two": (2, 0, 1, "all", 1),
    "trust": (1, 0, 1, "all", 0),
    "relative": (0, 1, 1, "all", 1),
    "lag8": (0, 1, 8, "all", 1),
    "lag32": (0, 1, 32, "all", 1),
    "owner": (0, 1, 1, "owner", 1),
    "owner8": (0, 1, 8, "owner", 1),
    "recent42": (0, 1, 1, "42", 1),
    "recent80": (0, 1, 1, "80", 1),
    "admitted": (0, 1, 1, "admitted", 1),
}
COLUMNS = (
    "offers",
    "take",
    "win",
    "gain",
    "relative_fail",
    "strict_fail",
    "person_fail",
    "possible_fail",
    "strict_low",
    "person_low",
    "relative_low",
    "possible_low",
    "person_relative_fail",
    "person_relative_low",
)
# A failure counts a history once even if several prefixes or people violate the limit.
WORLDS = ("fixed", "fault", "lasting", "return")


def balance(r, a, h, spent, successes, faults):
    demand(
        min(r, a, h, spent, successes) >= 0 and a <= 20 and successes <= spent and faults in (0, 1),
        "budget",
    )
    repair = (40 - a if successes else a if h else 0) * faults
    return 20 * r + a * h - (20 - a) * spent + (40 - a) * successes - repair


def decide(offers, owner, seen, rule):
    r, a, lag, scope, errors = POLICIES[rule]
    use = []
    prior = []
    all_h = np.flatnonzero(seen).tolist()
    index = {}
    if scope == "owner":
        index = {p: [t for t in all_h if owner[t] == p] for p in {owner[t] for t in offers}}
    if scope == "admitted":
        all_h = [t for t in offers if seen[t]]
    for t in offers:
        stop = max(60, t - lag + 1)

        def can_pay(start, now=t, end=stop):
            who = owner[now]
            eligible = [v for v in prior if v >= start and (scope != "owner" or owner[v] == who)]
            paid = [v for v in eligible if v < end]
            c = sum(not seen[v] for v in paid)
            times = index[who] if scope == "owner" else all_h
            h = max(0, bisect_left(times, end) - bisect_left(times, start)) - (len(paid) - c)
            return balance(r, a, h, len(eligible), c, errors) >= 20 - a

        ok = can_pay(60)
        if ok and scope.isdigit():
            ok = can_pay(max(60, t - int(scope)))
        if ok:
            prior.append(t)
        use.append(ok)
    return use


def realized(chosen, owner, h_good, h_shown, rule):
    r, a, _, scope, _ = POLICIES[rule]
    # A step using H cannot lower the running floor, even after charging one faulty positive.
    strict = by_owner = 0
    relaxed = worst = own_rel = 20 * r
    adopted = Counter()
    take_win = Counter()
    shown_win = points = 0
    for n, t in enumerate(chosen, 1):
        who = owner[t]
        adopted[who] += 1
        take_win[who] += int(not h_good[t])
        points += 1 - 2 * int(h_good[t])
        shown_win += int(not h_shown[t])
        one = 2 * take_win[who] - adopted[who]
        strict = min(strict, points)
        by_owner = min(by_owner, one)
        true_h = int(h_good[60 : t + 1].sum())
        personal = int(h_good[60 : t + 1][owner[60 : t + 1] == who].sum())
        relaxed = min(relaxed, 20 * (r + points) + a * true_h)
        own_rel = min(own_rel, 20 * (r + one) + a * personal)
        all_shown = int(h_shown[60 : t + 1].sum())
        lower = balance(r, a, all_shown - n + shown_win, n, shown_win, 1)
        worst = min(worst, lower)
        demand(lower <= 20 * (r + points) + a * true_h, "impossible ledger")
    if rule != "trust":
        demand(worst >= 0 and relaxed >= 0, "relative protection")
        if scope == "owner":
            demand(own_rel >= 0, "individual protection")
    return [
        int(relaxed < 0),
        int(strict < 0),
        int(by_owner < 0),
        int(worst < 0),
        strict,
        by_owner,
        relaxed,
        worst,
        int(own_rel < 0),
        own_rel,
    ]


def trials(raw, part, wire, offset):
    for ident, bucket in groupby(range(len(raw)), key=lambda i: bytes(raw[i, 1:6])):
        side, rep, model, init, world = ident
        demand(9 <= rep <= 56 and (rep <= 32 if offset else rep >= 33), "repetition")
        row = wire[side, (rep - 9) % 24, model, init, world]
        owner = row >> 3
        h = row & 1
        good = h == ((row >> 2) & 1)
        shown = h == ((row >> 1) & 1)
        demand(int(np.sum(good != shown)) == int(world == 1), "ordinary receipts")
        records = list(bucket)
        ticks = [256 * int(raw[i, 7]) + int(raw[i, 8]) for i in records]
        demand(ticks == sorted(set(ticks)) and ticks[0] >= 60 and ticks[-1] < 680, "time")
        for t, i in zip(ticks, records, strict=True):
            demand(
                owner[t] == raw[i, 9] and h[t] == raw[i, 12] and good[t] == (raw[i, 10] == h[t]),
                "reference",
            )
        flags = list(members([int(part["key"][i]) for i in records], "started"))
        offers = [t for t, ok in zip(ticks, flags, strict=True) if ok]
        ids = [i for i, ok in zip(records, flags, strict=True) if ok]
        if offers:
            yield world, cut(side, int(rep) + offset, model), offers, ids, owner, good, shown


def report(series, part, goal, rule):
    totals = [[0] * len(COLUMNS) for _ in WORLDS]
    cells = [0] * 160
    selected = bytearray()
    periods = [[0, 0, 0] for _ in range(3)]
    excess = 0
    for world, second, times, ids, people, truth, seen in series:
        mask = decide(times, people, seen, rule)
        selected.extend(mask)
        chosen = []
        wins = 0
        for flag, t, i in zip(mask, times, ids, strict=True):
            if flag:
                gain = int(part["delta"][i])
                demand(gain == 1 - 2 * int(truth[t]), "label")
                g = int(part["group"][i]) * 5
                cells[g + world] += gain
                if part["aligned"][i]:
                    cells[g + 4] += gain
                if world == 3:
                    excess += int(part["extra"][i])
                chosen.append(t)
                wins += int(gain > 0)
            if world == 3:
                block = periods[int(t >= second) + int(t >= second + 20)]
                block[0] += 1
                block[1] += flag
                if flag:
                    block[2] += gain
        ys = [
            len(times),
            len(chosen),
            wins,
            2 * wins - len(chosen),
            *realized(chosen, people, truth, seen, rule),
        ]
        values = totals[world]
        for k, v in enumerate(ys):
            values[k] = min(values[k], v) if COLUMNS[k].endswith("_low") else values[k] + v
    above = Fraction(excess, part["unit"])
    ok = sum(all(cells[k + j] >= int(j == 4) for j in range(5)) for k in range(0, 160, 5))
    absolute = all(r[5] == 0 and r[6] == 0 for r in totals)
    return dict(
        worlds=dict(zip(WORLDS, totals, strict=True)),
        periods=periods,
        cells=cells,
        good=ok,
        over=[above.numerator, above.denominator],
        moves=hashlib.sha256(selected).hexdigest(),
        passed=absolute and ok == 32 and above > 0 and totals[3][3] >= goal,
    )


def score(wires, qualified):
    root = ROOT / "research"
    file = root / "evidence/qualified-check.json"
    ledger = json.loads(file.read_bytes())
    meta = json.loads((wires / "meta.json").read_bytes())
    trials_info = ledger["trace"]["trials"]
    demand(
        digest(file) == LOG
        and digest(root / "REALIZED_RESERVE_PROTOCOL.md") == PLAN
        and digest(root / "evidence/owner-balance.json") == PARENT
        and set(trials_info) == set(meta["panels"])
        and meta
        == dict(protocol=PLAN, parent=PARENT, log=LOG, har=SOURCE, wisdm=SHA, panels=meta["panels"]),
        "study",
    )
    tables = {}
    for tag, info in trials_info.items():
        print(tag, flush=True)
        with gzip.open(wires / (tag + ".gz")) as f:
            data = f.read(5222401)
        stamp = meta["panels"][tag]
        demand(
            len(data) == stamp["n"] == 5222400 and hashlib.sha256(data).hexdigest() == stamp["truth"],
            "trace",
        )
        wire = np.frombuffer(data, dtype="u1").reshape(2, 24, 20, 2, 4, 680)
        rows = read_part(qualified / (tag + ".bin.gz"), info)
        tables[tag] = {}
        for j, name in enumerate(ARMS):
            ref = ledger["trials"][tag][name]
            raw = rows[rows[:, 0] == j]
            _, _, goal, part = partition(raw)
            paths = list(trials(raw, part, wire, info["origin"]))
            required = int(goal[190])
            demand(
                required == ref["required"]
                and len(raw) == ref["events"]
                and sum(len(r[2]) for r in paths if r[0] == 3)
                == sum(ref["methods"]["started"]["coverage"]["people"]),
                "admission",
            )
            tables[tag][name] = dict(
                required=required,
                active=len(paths),
                methods={k: report(paths, part, required, k) for k in POLICIES},
            )
    return dict(
        schema="tfcd.realized-reserve.v1",
        protocol=PLAN,
        parent=PARENT,
        trace=meta,
        primary="relative",
        fields=list(COLUMNS),
        panels=tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wires", "qualified", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "destination")
    write(args.out, score(args.wires, args.qualified))
