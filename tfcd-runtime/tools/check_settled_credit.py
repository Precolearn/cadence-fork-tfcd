"""Verify paths by branching on possible replies before the first incorrect response."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from check_query_cost import prepare
from check_recipient import reconstruct
from check_selective_check import pieces, read
from check_validity import ROOT, require, sha

PLAN = "748737550a54096c37d3effde630ff1f0cb624155663b07c24393e8ef28f1862"
PARENT = "2276a4a4172e52b94b8c29df9be77b598e7254e3767c69cbceae75030ed31026"
STYLES = ("two", "withdraw", "first", "pair", "confirm", "single", "direct")


def include(j):
    a, m, k, trend = (bool(j & (1 << b)) for b in range(4))
    return sum((a, m, k)) >= 2 or (trend and a)


def next_replies(method, right, completed):
    """Yield each possible observation once. Charge only raw replies actually requested."""
    if method == "direct" or (method == "pair" and completed == 1):
        yield True, 0, 0, False
    elif method in ("two", "withdraw") and completed == 2:
        yield method == "two", 0, 3, False
    elif method == "single" or (method == "first" and completed) or completed == 3:
        yield right, 1, completed, False
        yield not right, 1, completed, True
    else:
        # A correct H ends the exchange. A false C draws a second reply.
        if not right:
            yield False, 1, completed, False
            yield False, 2, completed, True
        else:
            yield True, 2, completed + int(method != "confirm"), False
            yield False, 1, completed, True
            yield False, 2, completed, True


@lru_cache(maxsize=2048)
def expand(method, values):
    require(method in STYLES, "method")

    def walk(index, level, consumed):
        if index == len(values):
            yield ()
            return
        for adopt, charge, into, bad in next_replies(method, values[index], level):
            if consumed and bad:
                continue
            for suffix in walk(index + 1, into, consumed or bad):
                yield ((int(adopt), charge), *suffix)

    paths = list(walk(0, 0, False))
    require(len(paths) == 1 + sum(fee for _, fee in paths[0]), "fault count")
    return paths


def account(events, actions):
    outcomes = Counter()
    balance = bottom = 0
    for event, (take, _) in zip(events, actions, strict=True):
        if take:
            balance += event[5]
            bottom = min(bottom, balance)
            for col, delta in pieces(event):
                outcomes[col] += delta
    return bottom, outcomes


def recount(routes, needed, available, method, *, branches=None):
    reference = Counter()
    max_loss = Counter()
    combined = Counter()
    extras = []
    costs = Counter()
    initial_min = minimum = damaged = 0
    peaks = [0, 0]
    take = 0
    for pending in routes:
        if branches is None:
            variants = expand(method, tuple(x[5] > 0 for x in pending))
        else:
            variants = branches(method, tuple((x[0], x[5] > 0) for x in pending))
        clean = variants[0]
        take += len(clean)
        for e, (issued, paid) in zip(pending, clean, strict=True):
            costs["questions"] += int(paid > 0)
            costs["additional"] += int(paid == 2)
            if issued and not paid:
                costs["free"] += 1
                if e[2] == 3:
                    costs[e[5]] += 1
        floor, base = account(pending, clean)
        initial_min = min(initial_min, floor)
        reference.update(base)
        worst = base.copy()
        fees = [sum(j for _, j in v) for v in variants]
        extras.append(max(fees) - fees[0])
        peaks = [max(peaks[0], fees[0]), max(peaks[1], max(fees))]
        for alternate in variants[1:]:
            value, other = account(pending, alternate)
            floor = min(floor, value)
            for slot in worst.keys() | other.keys():
                worst[slot] = min(worst[slot], other[slot])
        minimum = min(minimum, floor)
        damaged += int(floor < 0)
        for slot in worst:
            change = base[slot] - worst[slot]
            max_loss[slot] = max(change, max_loss[slot])
            combined[slot] += change
    views = {}
    options = (
        ("clean", Counter(), initial_min, 0),
        ("single", max_loss, minimum, max(extras, default=0)),
        ("stream", combined, minimum, sum(extras)),
    )
    for scale, impact, low, bump in options:
        score = [reference[i] - impact[i] for i in range(192)]
        count = sum(min(score[c:128:32]) >= 0 and score[c + 128] > 0 for c in range(32))
        people = score[160:190]
        surplus = Fraction(score[-1])
        total = costs["questions"] + costs["additional"] + bump
        good = count == 32 and min(people) >= 0 and surplus > 0 and score[190] >= needed
        views[scale] = dict(
            votes=total,
            peak=peaks[int(scale != "clean")],
            cells=count,
            protected=sum(x >= 0 for x in people),
            minimum=min(people),
            gain=score[190],
            above=[surplus.numerator, surplus.denominator],
            prefix=low,
            score=good,
            passed=good and total <= available and low >= 0,
        )
    return dict(
        asked=costs["questions"],
        seconds=costs["additional"],
        direct=costs["free"],
        return_direct=[costs[1], costs[-1]],
        admitted=take,
        violating_paths=damaged,
        risk=views,
    )


def verify_stage(rows, *, styles=STYLES, branches=None):
    all_events = prepare(rows, draws=range(9, 249))
    selected = defaultdict(list)
    for line, event in zip(rows, all_events, strict=True):
        if include(event[0]):
            key = line[1:6]
            selected[key].append((int.from_bytes(line[7:9], "big"), event))
    routes = []
    for seq in selected.values():
        require(len({t for t, _ in seq}) == len(seq), "duplicate clock")
        routes.append([e for _, e in sorted(seq)])
    demand = sum(e[5] for e in all_events if e[2] == 3)
    return dict(
        events=len(rows),
        required=demand,
        methods={m: recount(routes, demand, len(rows), m, branches=branches) for m in styles},
    )


def archives(old, mid, recent, last, fifth, sixth, har):
    chunks, source = read(old, mid, recent, last, fifth, har)
    ref = ROOT / "research/evidence/selective-check.json"
    require(sha(ref) == PARENT and sha(ROOT / "research/SETTLED_CREDIT_PROTOCOL.md") == PLAN, "inputs")
    meta = json.loads(ref.read_bytes())
    with gzip.open(sixth) as f:
        previous = f.read(meta["events"] * 19 + 1)
    require(
        len(previous) == meta["events"] * 19 and hashlib.sha256(previous).hexdigest() == meta["disputes"],
        "blocks seven and eight",
    )
    return [*chunks, previous], source


def check(old, mid, recent, last, fifth, sixth, har, archive, report):
    prior, source = archives(old, mid, recent, last, fifth, sixth, har)
    with TemporaryDirectory() as temp:
        raw, wire = reconstruct(Path(temp), har, range(201, 249))
    with gzip.open(archive) as f:
        require(f.read(len(raw) + 1) == raw, "last two ledgers")
    buckets = defaultdict(list)
    for chunk, valid in zip([*prior, raw], ((0, 1), (2,), (3,), (4,), (5,), (6, 7), (8, 9)), strict=True):
        for j in range(0, len(chunk), 19):
            data = chunk[j : j + 19]
            n = (data[2] - 9) // 24
            require(len(data) == 19 and data[0] in (0, 1) and n in valid, "data interval")
            buckets[data[0], n].append(data)
    rebuilt = {}
    for arm, key in enumerate(("native", "dual64")):
        values = []
        for n in range(10):
            values.append(verify_stage(buckets[arm, n]))
            print("Checked", key, n, flush=True)
        rebuilt[key] = values
    passed = all(
        z["methods"]["two"]["risk"]["single"]["passed"] for pack in rebuilt.values() for z in pack[8:]
    )
    trace = dict(
        selection=dict(protocol=PLAN, prior=PARENT, har=source, draws=[[201, 224], [225, 248]]),
        wire=wire,
        events=len(raw) // 19,
        streams=30720,
        ticks=20889600,
        disputes=hashlib.sha256(raw).hexdigest(),
    )
    outcome = dict(
        schema="tfcd.settled-credit.v1",
        prior=PARENT,
        protocol=PLAN,
        trace=trace,
        layouts=rebuilt,
        keys=[j for j in range(16) if include(j)],
        passed=passed,
    )
    require(outcome == json.loads(report.read_bytes()), "different fees or scores")
    print("Verified reply branches for all ten stages in both layouts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("old", "mid", "recent", "last", "fifth", "sixth", "har", "archive", "report"):
        p.add_argument(item, type=Path)
    check(**vars(p.parse_args()))
