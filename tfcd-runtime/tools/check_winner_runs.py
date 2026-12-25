"""Use all legal binary words as witnesses for each settled and pending prefix."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

from check_paired_receipt import split_rows
from check_query_cost import prepare
from check_validity import ROOT, require, sha

LABELS = ["fixed", "fault", "lasting", "return"]
FIELDS = [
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
]


def legal(bits, L):
    # Discard the uncompleted (possibly empty) right edge.
    runs = "".join(map(str, bits)).split("0")[:-1]
    return all(not r or len(r) >= L for r in runs)


@lru_cache(maxsize=1024)
def words(n, L):
    require(n <= 13, "exhaustive limit")
    return tuple(v for v in product((0, 1), repeat=n) if legal(v, L))


@lru_cache(maxsize=65536)
def compatible(n, L, observed):
    return tuple(
        v for v in words(n, L) if sum(int(x != y) for x, y in zip(v, observed, strict=False)) <= 1
    )


def direct(L, observed, chosen):
    n = len(chosen)
    require(0 <= len(observed) < n, "unsettled")
    return min(
        (
            sum((2 * z - 1) * a for z, a in zip(word, chosen, strict=True))
            for word in compatible(n, L, observed)
        ),
        default=None,
    )


def evaluate(seq, separate, delay, name, length):
    leader = []
    blocked = []
    groups = defaultdict(list)
    own = Counter()
    ever_wrong = False
    active = set()
    first_cost = False
    all_low = person_low = 0
    veto_hits = 0
    breach = {}
    reject = {}
    for j, (tick, p, step, seen, *_) in enumerate(seq):
        k = p if separate else 0
        previous = groups[k]
        observed = tuple(seq[h][3] for h in previous if tick >= seq[h][0] + delay)
        choices = tuple(leader[h] for h in previous)
        if name in ("last", "two"):
            count = 1 if name == "last" else 2
            use = int(len(observed) >= count and sum(observed[-count:]) == count)
            stop = False
        else:
            cost = direct(length, observed, (*choices, 1))
            stop = cost is None
            use = int(not stop and cost >= 0)
        if stop:
            reject.setdefault(k, j)
            veto_hits += int(step == -1)
        leader.append(use)
        blocked.append(int(stop))
        previous.append(j)
        ever_wrong |= step != 2 * seen - 1
        if use:
            first_cost |= p not in active and step == -1
            active.add(p)
            own[p] += step
            all_low = min(all_low, sum(own.values()))
            person_low = min(person_low, own[p])
            if (own[p] if separate else sum(own.values())) < 0:
                breach.setdefault(k, j)
    invalid = set()
    all_done = set()
    timely = set()
    raw = False
    for key, indices in groups.items():
        true = tuple(int(seq[h][2] == 1) for h in indices)
        if not legal(true, length):
            invalid.add(key)
        received = tuple(seq[h][3] for h in indices)
        if not legal(received, length):
            raw = True
        if not compatible(len(received), length, received):
            all_done.add(key)
        before = tuple(seq[h][3] for h in indices if seq[h][0] + delay < 680)
        if not compatible(len(before), length, before):
            timely.add(key)
    net = sum(own.values())
    metrics = [
        len(seq),
        sum(leader),
        sum(a for a, e in zip(leader, seq, strict=True) if e[2] > 0),
        net,
        1,
        bool(active),
        all_low < 0,
        person_low < 0,
        net < 0,
        any(v < 0 for v in own.values()),
        all_low,
        person_low,
        bool(invalid),
        bool(reject),
        bool(invalid.intersection(breach)),
        any(k not in invalid for k in breach),
        first_cost,
        person_low < 0 and not first_cost,
        veto_hits,
        any(k in reject and reject[k] > v for k, v in breach.items()),
        any(k not in reject for k in breach),
        ever_wrong,
        sum(blocked),
        bool(timely),
        bool(all_done),
        any(k not in all_done for k in breach),
        raw,
        any(k not in all_done for k in invalid),
    ]
    return bytes(leader), bytes(blocked), list(map(int, metrics))


def report(streams, required, size):
    results = {}
    for d in (1, 4):
        for who in ("own", "all"):
            for name, n in [
                ("last", 2 * d),
                ("two", 3 * d + 2),
                ("free", 1),
                ("long", 3 * d + 2),
                ("short", d + 2),
            ]:
                actions = hashlib.sha256()
                disputes = hashlib.sha256()
                outcomes = {k: [0] * len(FIELDS) for k in LABELS}
                grid = Counter()
                people = Counter()
                surplus = Fraction()
                for w, events in streams:
                    y, b, raw = evaluate(events, who == "own", d, name, n)
                    actions.update(y)
                    disputes.update(b)
                    record = outcomes[LABELS[w]]
                    for j, v in enumerate(raw):
                        if FIELDS[j] in ("worst", "own_worst"):
                            record[j] = min(record[j], v)
                        else:
                            record[j] += v
                    for flag, (_, p, delta, _, g, phase, extra) in zip(y, events, strict=True):
                        if flag:
                            grid[g, w] += delta
                            if w == 3:
                                people[p] += delta
                                surplus += extra
                                if phase == 1:
                                    grid[g, 4] += delta
                cells = [grid[i // 5, i % 5] for i in range(160)]
                personal = [people[i] for i in range(size)]
                good = 32 - len({i // 5 for i, x in enumerate(cells) if x < int(i % 5 == 4)})
                score = (
                    good == 32
                    and min(personal) >= 0
                    and outcomes["return"][3] >= required
                    and surplus > 0
                )
                passes = score and all(v[6] == v[7] == v[12] == 0 for v in outcomes.values())
                results[f"{who}-{d}-{name}"] = dict(
                    worlds=outcomes,
                    good=good,
                    personal=personal,
                    cells=cells,
                    over=[surplus.numerator, surplus.denominator],
                    score=score,
                    passed=passes,
                    length=n,
                    moves=actions.hexdigest(),
                    stops=disputes.hexdigest(),
                )
    return results


def read(records, info, wire):
    start = info["draws"][0] - info["origin"]
    points = prepare(records, draws=range(start, start + 24))
    grouped = defaultdict(list)
    for row, point in zip(records, points, strict=True):
        side, rep, model, init, w = row[1:6]
        tick = int.from_bytes(row[7:9], "big")
        addr = (((side * 24 + rep - start) * 20 + model) * 2 + init) * 4 + w
        received = wire[addr * 680 + tick]
        require(
            received % 2 == row[12] and received // 4 % 2 == row[10] and received // 8 == row[9],
            "receipt",
        )
        observed = int(received // 2 % 2 != row[12])
        _, g, _, phase, p, z, matched = point
        grouped[row[1:6]].append((tick, p, z, observed, g, phase, matched))
    required = sum(x[5] for x in points if x[2] == 3)
    streams = [(key[4], seq) for key, seq in grouped.items()]
    methods = report(streams, required, info["population"])
    return dict(required=required, events=len(records), paths=len(streams), methods=methods)


def edge(d, kind):
    end = {"last": 2 * d - 1, "dense": 2 * d + 2, "sparse": 3 * d + 1}[kind]
    at = d if kind != "last" else -1
    ticks = list(range(end + d))
    if kind == "sparse":
        for i in range(d + 1, len(ticks)):
            ticks[i] += d - 1
    mask = []
    for t in ticks:
        ids = [j for j, s in enumerate(ticks) if s <= t - d]
        need = 1 if kind == "last" else 2
        yes = len(ids) >= need and all((j < end) != (j == at) for j in ids[-need:])
        mask.append(int(yes))
    score = sum(mask[:end]) - sum(mask[end:])
    require(score == -1, "one below boundary")
    return dict(d=d, kind=kind, times=ticks, positive=end, corrupt=at, actions=mask, gain=score)


def verify(qualified, wires, report_file):
    ev = ROOT / "research/evidence"
    log = ev / "qualified-check.json"
    full = ev / "realized-reserve.json"
    ledger = json.loads(log.read_bytes())["trace"]
    meta = json.loads(full.read_bytes())["trace"]
    require(
        json.loads((wires / "meta.json").read_bytes()) == meta
        and meta["log"] == sha(log)
        and json.loads((qualified / "trace.json").read_bytes()) == ledger,
        "inputs",
    )
    saved = json.loads(report_file.read_bytes())
    panels = {}
    for tag, info in ledger["trials"].items():
        print(tag, flush=True)
        with gzip.open(wires / (tag + ".gz")) as f:
            body = f.read(5222401)
        with gzip.open(qualified / (tag + ".bin.gz")) as f:
            raw = f.read(19 * info["events"] + 1)
        require(
            len(body) == 5222400 and hashlib.sha256(body).hexdigest() == meta["panels"][tag]["truth"],
            "local",
        )
        require(
            len(raw) == 19 * info["events"] and hashlib.sha256(raw).hexdigest() == info["disputes"],
            "disagreements",
        )
        page = panels[tag] = {}
        for arm, rows in split_rows(raw):
            ans = read(rows, info, body)
            ref = saved["panels"][tag][arm]
            for label, trial in ans["methods"].items():
                require(trial == ref["methods"][label], f"{tag} {arm} {label}")
            page[arm] = ans
    witnesses = [edge(t, k) for t in range(1, 17) for k in ("last", "dense", "sparse")]
    require(
        saved
        == dict(
            schema="tfcd.winner-runs.v1",
            protocol=sha(ev.parent / "WINNER_RUNS_PROTOCOL.md"),
            parent=sha(ev / "order-effect.json"),
            log=sha(log),
            wire=sha(full),
            fields=FIELDS,
            primary="own-4-long",
            panels=panels,
            limits=witnesses,
        ),
        "aggregate",
    )
    print("Verified all compatible winner words, late refutations, realized losses and sharp witnesses.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("qualified", "wires", "report_file"):
        parser.add_argument(label, type=Path)
    verify(**vars(parser.parse_args()))
