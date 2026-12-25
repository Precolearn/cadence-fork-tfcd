"""Independently simulate each possible raw answer and certify both five-stage optima and holdout."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

from check_query_cost import inequalities, prepare, tree
from check_query_tolerance import ARMS, MODES, checked_inputs, constrain, penalties
from check_recipient import reconstruct
from check_validity import ROOT, require, sha

PROTOCOL = "7d31876f1e5729cfd9d6074ea527268927229b8bce80b300afea4305538ee384"
PARENT = "39de74d495eeb2f67e0b334554842211650c3b5bb84f6753e5983ee82473d6ed"
NAMES = ("confirm", "no_direct", "majority")


def answer(method, truth, error):
    require(method in NAMES, "method")
    replies = []
    for t in (1, 2, 3):
        replies.append(truth ^ (t == error))
        if method != "majority" and not replies[-1]:
            return False, t
        if t == 2 and replies[0] == replies[1]:
            return replies[0], 2
    return sum(replies) >= 2, 3


@lru_cache(maxsize=6)
def cases(method, truth):
    ok, bill = answer(method, truth, 0)
    require(ok == truth, "clean response")
    later = [answer(method, truth, i) for i in range(1, bill + 1)]
    changed = any(reply != ok for reply, _ in later)
    require(not changed or ok, "harmful adoption")
    return bill, max(n for _, n in later), changed


def table(code):
    require(type(code) is int and 0 <= code < 3**16, "bad table number")
    seq = []
    for _ in range(16):
        code, n = divmod(code, 3)
        seq.append(n)
    return seq


def prepare_stage(rows):
    events = prepare(rows, draws=range(9, 153))
    paths = [tuple(r[1:6]) for r in rows]
    unit = lcm(*(e[-1].denominator for e in events))
    return events, paths, inequalities(events), unit


def tally(stage, code, method):
    events, paths, (_, _, target), _ = stage
    how = table(code)
    require(method != "no_direct" or 1 not in how, "unverified shared answer")
    total = [0] * 191 + [Fraction()]
    protected = defaultdict(dict)
    asks = traffic = borrowed = contribution = 0
    cost = Counter()
    more = Counter()
    for (j, g, w, b, p, d, extra), path in zip(events, paths, strict=True):
        if how[j] == 0:
            continue
        if how[j] == 2:
            asks += 1
            due, upper, at_risk = cases(method, d == 1)
            cost[path] += due
            more[path] = max(more[path], upper - due)
            if d == -1:
                continue
            if w == 3:
                traffic += 1
        else:
            at_risk = False
            if w == 3:
                borrowed += 1
                contribution += d
        factors = [(5 * g + w, d)]
        if w == 3:
            if b == 1:
                factors.append((5 * g + 4, d))
            factors.extend([(160 + p, d), (190, d), (191, extra)])
        for slot, amount in factors:
            total[slot] += amount
            if at_risk:
                risk = protected[slot]
                risk[path] = max(risk.get(path, 0), amount)
    baseline = sum(cost.values())
    peak = max(cost.values(), default=0)
    ceiling = max((v + more[k] for k, v in cost.items()), default=0)
    views = {}
    for kind in MODES:
        worst = total.copy()
        if kind != "clean":
            for slot, bucket in protected.items():
                worst[slot] -= (max if kind == "single" else sum)(bucket.values())
        groups = sum(min(worst[i : i + 4]) >= 0 and worst[i + 4] > 0 for i in range(0, 160, 5))
        people = sum(x >= 0 for x in worst[160:190])
        q = worst[-1]
        views[kind] = dict(
            guaranteed=worst[190],
            cells=groups,
            protected=people,
            minimum_person=min(worst[160:190]),
            above=[q.numerator, q.denominator],
            passed=groups == 32 and people == 30 and worst[190] >= target[190] and q > 0,
        )
    return dict(
        code=code,
        events=len(events),
        queries=asks,
        direct=borrowed,
        direct_gain=contribution,
        screened_gain=traffic,
        required=target[190],
        votes=baseline,
        max_votes=[baseline, baseline + max(more.values(), default=0), baseline + sum(more.values())],
        peak=[peak, ceiling, ceiling],
        risk=views,
    )


def expand(record, stages, method, mode):
    n, condition, mask, length, proof = record
    require(type(n) is int and 0 <= n < len(stages) and type(mask) is int and 0 < mask < 65536, "mask")
    events, streams, *_ = stages[n]
    hits = {}
    for i, event in enumerate(events):
        if not ((mask >> event[0]) & 1) or not cases(method, event[5] == 1)[2]:
            continue
        weight = dict(penalties(event)).get(condition, 0)
        unit = None if mode == "single" else streams[i]
        if weight > hits.get(unit, (0, -1))[0]:
            hits[unit] = weight, i
    positions = sorted(i for _, i in hits.values())
    tape = b"".join(i.to_bytes(4, "little") for i in positions)
    require(length == len(positions) > 0 and hashlib.sha256(tape).hexdigest() == proof, "position list")
    return [n, condition, positions]


def prove(stages, record, method, mode):
    require(
        set(record) == {"best", "necessary", "masks"} and method in NAMES and mode in MODES[1:],
        "certificate",
    )
    choices = (0, 2) if method == "no_direct" else (0, 1, 2)
    cost = [0] * 16
    conditions = []
    goals = []
    for events, _, (_, scores, needs), _ in stages:
        conditions.extend(scores)
        goals.extend(needs)
        for j, _, _, _, _, delta, _ in events:
            cost[j] += cases(method, delta == 1)[0]
    for spec in record["masks"]:
        cut = expand(spec, stages, method, mode)
        rule, minimum = constrain(cut, stages, mode)
        where = stages[cut[0]][0]
        require(all(cases(method, where[i][5] == 1)[2] for i in cut[2]), "impossible vote flip")
        conditions.append(rule)
        goals.append(minimum)
    verified = tree(cost, conditions, goals, choices)
    require(
        verified == dict(best=record["best"], count=record["necessary"]), "wrong optimum or cut count"
    )
    if record["best"] is None:
        return None
    price, code = record["best"]
    visits = [tally(s, code, method) for s in stages]
    require(
        all(v["risk"][mode]["passed"] for v in visits) and sum(v["votes"] for v in visits) == price,
        "not feasible",
    )
    return visits


def evaluate(stages, choices, post):
    names = [(m, b, m + "/" + b) for m in NAMES for b in MODES[1:]]
    require(set(choices) == set(post) == {tag for _, _, tag in names}, "comparisons")
    trials = {}
    for method, limit, tag in names:
        prove(stages[-1:], post[tag], method, limit)
        data = prove(stages[:-1], choices[tag], method, limit)
        if not data:
            trials[tag] = None
            continue
        code = data[0]["code"]
        last = tally(stages[-1], code, method)
        removed = None
        if method == "confirm":
            new_code = sum(2 * 3**i for i, n in enumerate(table(code)) if n == 2)
            removed = [tally(d, new_code, "no_direct") for d in stages]
        passed = last["risk"][limit]["passed"] and last["max_votes"][MODES.index(limit)] <= last["events"]
        trials[tag] = dict(scores=[*data, last], no_direct=removed, passed=passed)
        print("Verified", tag, code, last["votes"], flush=True)
    main = trials["confirm/single"]
    return dict(trials=trials, retrospective=post, passed=bool(main and main["passed"]))


def read_ledgers(old, mid, recent, last):
    study = ROOT / "research/evidence/query-tolerance.json"
    require(
        sha(study) == PARENT and sha(ROOT / "research/QUERY_CONFIRMATION_PROTOCOL.md") == PROTOCOL,
        "protocol",
    )
    info = json.loads(study.read_bytes())
    base, blocks = checked_inputs(old, mid, recent)
    with gzip.open(last, "rb") as f:
        raw = f.read(info["events"] * 19 + 1)
    require(
        len(raw) == info["events"] * 19 and hashlib.sha256(raw).hexdigest() == info["disputes"],
        "last stage",
    )
    require(info["har"] == base["har"], "same domain")
    return [*blocks, raw], info["har"]


def buckets(ledgers):
    result = defaultdict(list)
    for tape, indices in zip(ledgers, ((0, 1), (2,), (3,), (4,), (5,)), strict=True):
        require(len(tape) % 19 == 0, "truncated entry")
        for idx in range(0, len(tape), 19):
            item = tape[idx : idx + 19]
            stage = (item[2] - 9) // 24
            require(stage in indices and item[0] in (0, 1), "batch id")
            result[item[0], stage].append(item)
    return result


def check(old, mid, recent, last, har, archive, report):
    blocks, source = read_ledgers(old, mid, recent, last)
    require(sha(har) == source, "HAR")
    with TemporaryDirectory() as scratch:
        raw, trace = reconstruct(Path(scratch), har, range(129, 153))
    with gzip.open(archive, "rb") as stream:
        require(stream.read(len(raw) + 1) == raw, "fresh answers")
    result = json.loads(report.read_bytes())
    grouped = buckets([*blocks, raw])
    choice = result["selection"]["choices"]
    require(set(choice) == set(ARMS), "arms")
    layouts = {}
    for arm, key in enumerate(ARMS):
        stages = [prepare_stage(grouped[arm, n]) for n in range(6)]
        layouts[key] = evaluate(stages, choice[key], result["layouts"][key]["retrospective"])
    expected = dict(
        schema="tfcd.query-confirmation.v1",
        protocol=PROTOCOL,
        prior=PARENT,
        selection=dict(choices=choice, protocol=PROTOCOL, prior=PARENT),
        layouts=layouts,
        har=source,
        trace=trace,
        events=len(raw) // 19,
        streams=15360,
        ticks=10444800,
        disputes=hashlib.sha256(raw).hexdigest(),
        passed=all(v["passed"] for v in layouts.values()),
    )
    require(result == expected, "confirmation score mismatch")
    print("Verified conditional, majority and no-direct-borrow comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("old", "mid", "recent", "last", "har", "archive", "report"):
        p.add_argument(a, type=Path)
    check(**vars(p.parse_args()))
