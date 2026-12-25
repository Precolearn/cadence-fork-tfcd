"""Try past evidence under explicit minimum-duration contracts on a frozen disagreement stream."""

import argparse
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from fault_eval import demand
from weight_action_scores import ARMS, LOG, ROOT, WIRES, WORLDS, histories, partition, read_part

from tfcd.artifacts import digest, write

PLAN = "59b08ae689a2149242a6dec9d9f97650e430f5c60ffa68fd844422d525abcb62"
PRIOR = "23b8065d6d4068d15042d298b9ab1bc435862de02cb932c83147f0adbefe9fce"
MAIN = "own-4-long"
LENGTHS = {
    "last": lambda d: 2 * d,
    "two": lambda d: 3 * d + 2,
    "free": lambda d: 1,
    "short": lambda d: d + 2,
    "long": lambda d: 3 * d + 2,
}
COLUMNS = (
    "offers",
    "take",
    "wins",
    "gain",
    "paths",
    "active",
    "below",
    "personal",
    "end",
    "personal_end",
    "worst",
    "own_worst",
    "invalid",
    "withdraw",
    "bad_contract_loss",
    "good_contract_loss",
    "first_loss",
    "later_loss",
    "h_wins_after_veto",
    "late_veto",
    "still_possible",
    "observed_error",
    "veto_opportunities",
    "by_horizon",
    "all_receipts",
    "loss_unresolved",
    "no_fault_allowance",
    "invalid_unresolved",
)


@lru_cache(maxsize=65536)
def margin(length, known, decisions):
    """Return None exactly when a past report prefix refutes the contract."""
    demand(length >= 1 and len(known) < len(decisions), "information")
    start = {(0, 0): 0}
    for t, take in enumerate(decisions):
        next_row = {}
        for (streak, spent), score in start.items():
            for c in (0, 1):
                if not c and 0 < streak < length:
                    continue
                faults = spent + int(t < len(known) and c != known[t])
                if faults > 1:
                    continue
                state = (min(length, streak + 1) if c else 0, faults)
                value = score + take * (2 * c - 1)
                if state not in next_row or next_row[state] > value:
                    next_row[state] = value
        start = next_row
        if not start:
            return None
    return min(start.values())


def contract(actual, length):
    count = 0
    for item in actual:
        if not item:
            if 0 < count < length:
                return False
            count = 0
        else:
            count += 1
    return True


def act(rule, length, known, previous):
    if rule == "last":
        return int(bool(known) and known[-1] == 1), False
    if rule == "two":
        return int(known[-2:] == b"\x01\x01"), False
    demand(rule in ("free", "short", "long"), "method")
    value = margin(length, known, previous + b"\x01")
    return int(value is not None and value >= 0), value is None


def choose(events, by_person, lag, rule):
    length = LENGTHS[rule](lag)
    demand(lag >= 1, "lag")
    slots = defaultdict(list)
    marks = bytearray(len(events))
    decisions = bytearray(len(events))
    for j, (tick, person, _, _) in enumerate(events):
        demand(not j or events[j - 1][0] < tick, "order")
        slots[person if by_person else 0].append(j)
    for indices in slots.values():
        times = []
        reports = bytearray()
        picks = bytearray()
        for j in indices:
            t, _, _, observed = events[j]
            visible = bisect_right(times, t - lag)
            choice, veto = act(rule, length, bytes(reports[:visible]), bytes(picks))
            decisions[j] = choice
            marks[j] = int(veto)
            times.append(t)
            picks.append(choice)
            # Only the outcome of the selected action is observed.
            success = choice == observed
            reports.append(int(choice == success))
    return decisions, marks


def status(events, decisions, marks, individual, lag, rule):
    account = Counter()
    borrowed = set()
    groups = defaultdict(list)
    total = low = own = 0
    first = False
    first_dip = {}
    first_stop = {}
    saved = 0
    error = False
    for i, ((_, p, z, seen), take, veto) in enumerate(zip(events, decisions, marks, strict=True)):
        error |= seen != z
        key = p if individual else 0
        groups[key].append(z)
        if veto:
            demand(not take, "empty set")
            first_stop.setdefault(key, i)
        if not take:
            saved += int(veto and z == 0)
            continue
        total += 2 * z - 1
        account[p] += 2 * z - 1
        if p not in borrowed and z == 0:
            first = True
        borrowed.add(p)
        low = min(low, total)
        own = min(own, account[p])
        if (account[p] if individual else total) < 0:
            first_dip.setdefault(key, i)
    invalid = {k for k, g in groups.items() if not contract(g, LENGTHS[rule](lag))}
    used = bool(first_stop)
    bad = first_dip.keys() & invalid
    good = first_dip.keys() - invalid
    late = any(k in first_stop and first_stop[k] > j for k, j in first_dip.items())
    undetected = bool(first_dip.keys() - first_stop.keys())
    if rule != "last" or not error:
        demand(not good, "conditional protection")
    if rule == "free":
        demand(not any(decisions) and not used, "unrestricted")
    demand(first_stop.keys() <= invalid, "false contradiction")
    # A last report may still arrive even when no new choice follows.
    limit = LENGTHS[rule](lag)
    final = set()
    horizon = set()
    naive = False
    for k in groups:
        local = [(t, shown) for t, p, _, shown in events if (p if individual else 0) == k]
        replies = bytes(v for _, v in local)
        if contract(replies, limit):
            continue
        naive = True
        if margin(limit, replies, bytes(len(replies) + 1)) is None:
            final.add(k)
            earlier = bytes(v for t, v in local if t + lag <= 679)
            if margin(limit, earlier, bytes(len(earlier) + 1)) is None:
                horizon.add(k)
    demand(first_stop.keys() <= horizon <= final <= invalid, "late receipts")
    return (
        len(events),
        sum(decisions),
        (sum(decisions) + total) // 2,
        total,
        1,
        int(bool(borrowed)),
        int(low < 0),
        int(own < 0),
        int(total < 0),
        int(any(v < 0 for v in account.values())),
        low,
        own,
        int(bool(invalid)),
        int(used),
        int(bool(bad)),
        int(bool(good)),
        int(first),
        int(own < 0 and not first),
        saved,
        int(late),
        int(undetected),
        int(error),
        sum(marks),
        int(bool(horizon)),
        int(bool(final)),
        int(bool(first_dip.keys() - final)),
        int(naive),
        int(bool(invalid - final)),
    )


def measure(paths, part, required, size, by_person, lag, rule):
    cells = [0] * 160
    accounts = [0] * size
    excess = 0
    stats = [[0] * len(COLUMNS) for _ in WORLDS]
    signature = bytearray()
    stops = bytearray()
    for world, ids, events, _ in paths:
        actions, veto = choose(events, by_person, lag, rule)
        signature.extend(actions)
        stops.extend(veto)
        values = status(events, actions, veto, by_person, lag, rule)
        dest = stats[world]
        for k, value in enumerate(values):
            dest[k] = min(dest[k], value) if k in (10, 11) else dest[k] + value
        for idx, flag in zip(ids, actions, strict=True):
            if flag:
                change = int(part["delta"][idx])
                offset = 5 * int(part["group"][idx])
                cells[offset + world] += change
                if world == 3:
                    accounts[int(part["p"][idx]) - 1] += change
                    excess += int(part["extra"][idx])
                    if part["aligned"][idx]:
                        cells[offset + 4] += change
    good = sum(min(cells[j : j + 4]) >= 0 and cells[j + 4] > 0 for j in range(0, 160, 5))
    above = Fraction(excess, part["unit"])
    ok = good == 32 and min(accounts) >= 0 and sum(accounts) >= required and above > 0
    return dict(
        worlds=dict(zip(WORLDS, stats, strict=True)),
        good=good,
        personal=accounts,
        cells=cells,
        over=[above.numerator, above.denominator],
        score=ok,
        passed=ok and not any(s[12] or s[7] or s[6] for s in stats),
        length=LENGTHS[rule](lag),
        moves=hashlib.sha256(signature).hexdigest(),
        stops=hashlib.sha256(stops).hexdigest(),
    )


def witness(d, kind):
    gap = d if kind == "sparse" else 1
    if kind == "last":
        length = 2 * d - 1
        rule, flip = "last", -1
    else:
        length = 2 * d + 2 if kind == "dense" else 3 * d + 1
        rule, flip = "two", d
    events = []
    for i in range(length + d):
        t = i + int(i > d) * (gap - 1)
        true = int(i < length)
        events.append((t, 1, true, true ^ int(i == flip)))
    actions, _ = choose(events, True, d, rule)
    gain = sum(a * (2 * r[2] - 1) for r, a in zip(events, actions, strict=True))
    demand(gain == -1, "boundary case")
    return dict(
        d=d,
        kind=kind,
        times=[t for t, _, _, _ in events],
        positive=length,
        corrupt=flip,
        actions=list(actions),
        gain=gain,
    )


def score(folder):
    ev = ROOT / "research/evidence"
    ref = ev / "qualified-check.json"
    demand(
        digest(ref) == LOG
        and digest(ev / "realized-reserve.json") == WIRES
        and digest(ev / "order-effect.json") == PRIOR
        and digest(ev.parent / "WINNER_RUNS_PROTOCOL.md") == PLAN,
        "study",
    )
    data = json.loads(ref.read_bytes())["trace"]
    orders = json.loads((ev / "order-effect.json").read_bytes())
    prev = ev / "weight-action.json"
    demand(
        orders["parent"] == digest(prev) and json.loads((folder / "trace.json").read_bytes()) == data,
        "trace",
    )
    earlier = json.loads(prev.read_bytes())["panels"]
    panels = {}
    for tag, meta in data["trials"].items():
        table = read_part(folder / (tag + ".bin.gz"), meta)
        page = panels[tag] = {}
        for j, arm in enumerate(ARMS):
            rows = table[table[:, 0] == j]
            _, _, goal, part = partition(rows)
            seq = list(histories(rows, part, meta["origin"]))
            required = int(goal[190])
            methods = {
                f"{scope}-{d}-{rule}": measure(
                    seq, part, required, meta["population"], scope == "own", d, rule
                )
                for scope in ("own", "all")
                for d in (1, 4)
                for rule in LENGTHS
            }
            for scope, old in (("own", "owner"), ("all", "last")):
                demand(
                    methods[f"{scope}-1-last"]["moves"] == earlier[tag][arm]["methods"][old]["moves"],
                    "prior comparison",
                )
            page[arm] = dict(required=required, events=len(rows), paths=len(seq), methods=methods)
            print(tag, arm, methods[MAIN]["worlds"]["return"][:8], flush=True)
    return dict(
        schema="tfcd.winner-runs.v1",
        protocol=PLAN,
        parent=PRIOR,
        log=LOG,
        wire=WIRES,
        fields=list(COLUMNS),
        primary=MAIN,
        panels=panels,
        limits=[witness(lag, name) for lag in range(1, 17) for name in ("last", "dense", "sparse")],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qualified", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "output")
    write(args.out, score(args.qualified))
