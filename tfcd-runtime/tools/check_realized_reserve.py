"""Replay realized reserve policies from visible receipts and check all path prefixes."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_paired_receipt import split_rows
from check_qualified_check import offers
from check_query_cost import prepare
from check_validity import ROOT, require, sha

WORLD = ("fixed", "fault", "lasting", "return")
FIELDS = [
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
]
STYLES = [
    "zero",
    "one",
    "two",
    "trust",
    "relative",
    "lag8",
    "lag32",
    "owner",
    "owner8",
    "recent42",
    "recent80",
    "admitted",
]


def settings(name):
    require(name in STYLES, "style")
    initial = {"one": 20, "two": 40, "trust": 20}.get(name, 0)
    relief = int(name not in ("zero", "one", "two", "trust"))
    lag = {"lag8": 8, "owner8": 8, "lag32": 32}.get(name, 1)
    return initial, relief, lag


def check_rule(name, indices, who, local):
    start, a, lag = settings(name)
    phase = np.arange(len(local))
    proposed = np.zeros(len(local), dtype=bool)
    proposed[indices] = True
    decisions = np.zeros_like(proposed)
    for t in indices:
        paid = (phase >= 60) & (phase <= t - lag)
        visible = local[: t - lag + 1] if t >= lag else []
        reported = np.zeros_like(proposed)
        reported[: len(visible)] = visible
        eligible = phase < t
        if name.startswith("owner"):
            eligible &= who == who[t]
        if name == "admitted":
            eligible &= proposed
        for n in [680, int(name[6:])] if name.startswith("recent") else [680]:
            scope = eligible & (phase >= t - n)
            successful = scope & paid & (reported != decisions)
            old_good = int((successful & ~decisions).sum())
            correct = int((successful & decisions).sum())
            uncertain = int((scope & decisions).sum()) - correct
            value = start + (old_good * a) + (20 * correct) - (20 - a) * uncertain
            if name != "trust":
                if correct:
                    value -= 40 - a
                elif old_good:
                    value -= a
            if value < 20 - a:
                break
        else:
            decisions[t] = True
    return decisions


def floors(name, taken, actual, visible, owners):
    start, a, _ = settings(name)
    gains = np.where(taken, np.where(actual, -1, 1), 0)
    net = np.cumsum(gains)
    strict = int(net.min())
    correct = actual.astype(int)
    correct[:60] = 0
    relative = int((start + 20 * net + a * correct.cumsum()).min())
    settled = visible.astype(int)
    settled[:60] = 0
    book = np.where(taken, np.where(visible, a - 20, 20), settled * a)
    faults = np.where(taken, np.where(visible, 0, 40 - a), settled * a)
    bad = int((start + book.cumsum() - np.maximum.accumulate(faults)).min())
    low = 0
    local = start
    for person in set(owners[taken]):
        subset = owners == person
        running = np.cumsum(gains[subset])
        low = min(low, int(running.min()))
        local = min(local, int((start + 20 * running + a * correct[subset].cumsum()).min()))
    return [
        int(relative < 0),
        int(strict < 0),
        int(low < 0),
        int(bad < 0),
        strict,
        low,
        relative,
        bad,
        int(local < 0),
        local,
    ]


def source(lines, wire, meta):
    first, last = meta["draws"]
    rep = range(first - meta["origin"], last + 1 - meta["origin"])
    data = prepare(lines, draws=rep)
    grouped = defaultdict(dict)
    for one, e in zip(lines, data, strict=True):
        i = int.from_bytes(one[7:9], "big")
        slot = grouped[one[1:6]]
        require(i not in slot, "overlap")
        slot[i] = (e[0], i, one, e)
    goal = sum(e[5] for e in data if e[2] == 3)
    streams = []
    for key, events in grouped.items():
        side, repetition, model, r, w = key
        block = (((side * 24 + rep.index(repetition)) * 20 + model) * 2 + r) * 4 + w
        buf = np.frombuffer(wire, dtype="u1", count=680, offset=680 * block)
        h = buf % 2
        owners = buf // 8
        actual = h == (buf // 4) % 2
        shown = h == (buf // 2) % 2
        require(np.count_nonzero(shown != actual) == int(w == 1), "error")
        for _, tick, one, _ in events.values():
            require(
                h[tick] == one[12] and owners[tick] == one[9] and (one[10] == one[12]) == actual[tick],
                "path",
            )
        options = list(offers([events[t] for t in sorted(events)], "started"))
        if options:
            rng = np.random.default_rng([25122641, side, repetition + meta["origin"], model])
            rng.integers(160, 241)
            cut = int(rng.integers(420, 501))
            streams.append((w, cut, options, owners, actual, shown))
    return goal, streams


def verify_policy(kind, streams, goal):
    counts = {name: [0] * 14 for name in WORLD}
    sectors = [[0, 0, 0] for _ in range(3)]
    matched = Fraction()
    cells = [0] * 160
    identity = hashlib.sha256()
    for w, switch, items, people, truth, seen in streams:
        steps = [i for _, i, _, _ in items]
        used = check_rule(kind, steps, people, seen)
        identity.update(used[steps].astype("u1").tobytes())
        wins = int((used & ~truth).sum())
        n = int(used.sum())
        scores = [len(steps), n, wins, wins - (n - wins), *floors(kind, used, truth, seen, people)]
        counter = counts[WORLD[w]]
        for i, value in enumerate(scores):
            if i in (8, 9, 10, 11, 13):
                counter[i] = min(counter[i], value)
            else:
                counter[i] += value
        for _, t, _, e in items:
            x = int(used[t])
            gain = e[5] * x
            base = 5 * e[1]
            cells[base + w] += gain
            if w == 3:
                if e[3] == 1:
                    cells[base + 4] += gain
                matched += e[6] * x
                entry = sectors[0 if t < switch else 1 if t < switch + 20 else 2]
                entry[0] += 1
                entry[1] += x
                entry[2] += gain
    passed = sum(min(cells[i : i + 4]) >= 0 and cells[i + 4] > 0 for i in range(0, 160, 5))
    safe = min(min(row[8:10]) for row in counts.values()) >= 0
    return dict(
        worlds=counts,
        periods=sectors,
        cells=cells,
        good=passed,
        over=[matched.numerator, matched.denominator],
        moves=identity.hexdigest(),
        passed=passed == 32 and safe and matched > 0 and counts["return"][3] >= goal,
    )


def verify(wires, qualified, report):
    root = ROOT / "research"
    ref = root / "evidence/qualified-check.json"
    ledger = json.loads(ref.read_bytes())["trace"]
    meta = json.loads((wires / "meta.json").read_bytes())
    saved = json.loads(report.read_bytes())
    plan = sha(root / "REALIZED_RESERVE_PROTOCOL.md")
    prior = sha(root / "evidence/owner-balance.json")
    require(
        meta["protocol"] == plan
        and meta["parent"] == prior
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
            for style in STYLES:
                result = verify_policy(style, events, target)
                require(result == saved["panels"][tag][arm]["methods"][style], f"{tag} {arm} {style}")
                methods[style] = result
            pages[tag][arm] = dict(required=target, active=len(events), methods=methods)
    require(
        saved
        == dict(
            schema="tfcd.realized-reserve.v1",
            protocol=plan,
            parent=prior,
            trace=meta,
            fields=FIELDS,
            primary="relative",
            panels=pages,
        ),
        "all",
    )
    print(
        "Verified admissions, realized balances, alternative labels, all relative and absolute prefixes."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("wires", "qualified", "report"):
        p.add_argument(label, type=Path)
    verify(**vars(p.parse_args()))
