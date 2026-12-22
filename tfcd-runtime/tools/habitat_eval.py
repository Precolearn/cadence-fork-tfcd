"""Fixed opportunity experiment, without the motor simulator or hidden-goal access."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tfcd.artifacts import digest
from tfcd.camp import replenish
from tfcd.habitat import INITIAL, MAX_LEVEL, POLICIES, RESERVE, SUN, Preference, choose, split
from tfcd.orchard import INTERVAL, condition, reward, room, sample
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/HABITAT_PROTOCOL.md"
SEEDS = range(200, 220)
VISITS = 160
COLUMNS = (
    "visits",
    "hit",
    "tie",
    "miss",
    "intake",
    "steps",
    "rests",
    "cost",
    "spill",
    "updates",
    "recalled",
    "tested",
    "dense",
    "prior_right",
    "prior_wrong",
    "prior_abstain",
    "simple",
    "expanded",
    "single_candidate",
    "stale",
)
OUTPUT = (
    "index",
    "side",
    "steps",
    "visits_rest",
    "level",
    "intake",
    "after",
    "candidate_count",
    "writing_count",
    "new_count",
    "recalled",
    "examined",
    "dense",
    "probe",
    "answer",
    "changed",
)


def forecast(brain, policy, pair):
    mask = brain.focus(policy)
    result = split(pair, mask)
    outcomes = [i for i, n in enumerate(result) if n]
    return outcomes[0] if len(outcomes) == 1 else 3


def solution(kind, pair):
    return {4: 0, 10: 1, 0: 2}[reward(kind, pair, 1)]


def phases(seed, turn):
    duration = 48 + seed % 11
    location = room(turn)
    shift = turn // duration
    yield "all"
    yield location
    yield ("first", "changed", "returned", "third")[shift]
    if 0 <= turn - 2 * duration < 8:
        yield "reentry"
    if turn >= INTERVAL and turn % INTERVAL < 4:
        boundary = turn - turn % INTERVAL
        if condition(seed, boundary - 1) == condition(seed, turn):
            yield "transfer"
    if turn % duration < 4 and turn >= duration:
        yield "onset"


def performance(row):
    _, _, cost, sleep, _, gain, _, focus, _, _, remember, seen, dense, guess, key, changed = row
    return Counter(
        dict(
            visits=1,
            hit=int(gain == 10),
            tie=int(gain == 4),
            miss=int(gain == 0),
            intake=gain,
            steps=cost,
            rests=sleep,
            cost=cost + 3,
            updates=int(changed),
            recalled=int(remember > 0),
            tested=seen,
            dense=dense,
            prior_right=int(guess == key),
            prior_wrong=int(guess != 3 and guess != key),
            prior_abstain=int(guess == 3),
            single_candidate=int(focus == 1),
        )
    )


def check_balance(rows, metrics):
    ensure(
        len(rows) == metrics["visits"] == VISITS
        and metrics["hit"] + metrics["tie"] + metrics["miss"] == VISITS,
        "missing visit",
    )
    ensure(
        metrics["prior_right"] + metrics["prior_wrong"] + metrics["prior_abstain"] == VISITS,
        "incorrect scoring set",
    )
    ensure(
        rows[-1][6]
        == INITIAL + metrics["rests"] * SUN + metrics["intake"] - metrics["cost"] - metrics["spill"],
        "resource error",
    )


def exercise(seed, feeds, policy):
    history = []
    brain = Preference()
    summary = {}
    fuel = INITIAL
    for turn, (offers, costs, held, random) in enumerate(feeds):
        if policy == "local" and turn and turn % INTERVAL == 0:
            brain = Preference()
        sleep = 0
        while fuel < RESERVE:
            sleep += 1
            fuel += SUN
        before = brain.focus(policy)
        vote = forecast(brain, policy, held)
        decision = choose(brain, offers, costs, fuel, policy=policy, random=random)
        selected = offers[decision.option]
        side = decision.side
        distance = costs[side - 1]
        mode = condition(seed, turn)
        truth = solution(mode, held)
        gain = reward(mode, selected, side)
        update = brain.observe(selected, side, gain, turn + 1, policy=policy)
        after, spill = replenish(fuel, distance, gain)
        ensure(0 < after <= MAX_LEVEL and decision.focus == before, "inconsistent prediction")
        recalled = brain.recall() if policy not in ("local", "forget") else None
        row = [
            decision.option,
            side,
            distance,
            sleep,
            fuel,
            gain,
            after,
            before.bit_count(),
            brain.active.mask.bit_count(),
            update.active.mask.bit_count(),
            recalled.serial if recalled else 0,
            decision.examined,
            decision.dense,
            vote,
            truth,
            int(update.changes > brain.changes),
        ]
        history.append(row)
        stats = performance(row)
        stats.update(
            dict(
                spill=spill,
                simple=int(before.bit_length() <= 64),
                expanded=int(before.bit_length() > 64),
                stale=int(recalled is not None and gain == 0),
            )
        )
        for phase in phases(seed, turn):
            summary.setdefault(phase, Counter()).update(stats)
        brain = update
        fuel = after
    check_balance(history, summary["all"])
    ensure(Preference.read(json.loads(json.dumps(brain.pack())), VISITS) == brain, "memory round trip")
    return history, summary, brain


def feed(seed):
    for t in range(VISITS):
        rng = np.random.default_rng([68257, seed, t])
        a, b = map(int, rng.integers(1, 7, size=2))
        draw = int(rng.integers(4)), int(rng.integers(1, 3))
        offers = sample(seed, t, room(t))
        held = sample(seed, t, room(t), held=True)[0]
        ensure(all(held.identity != p.identity for p in offers), "held signal leaked")
        yield offers, (a, b), held, draw


def strip(history):
    return [row[:11] + row[13:] for row in history]


def solve(verbose=False):
    totals = {}
    individuals = {}
    logs = {}
    for seed in SEEDS:
        feeds = list(feed(seed))
        rows = {}
        members = {}
        reference = None
        for policy in POLICIES:
            log, scores, book = exercise(seed, feeds, policy)
            if policy == "active":
                reference = (strip(log), book)
            if policy == "dense":
                ensure(reference == (strip(log), book), "dense evaluation changed behaviour")
                ensure(scores["all"]["dense"] == 4 * VISITS, "missing dense comparison")
            rows[policy] = log
            members[policy] = {k: [v[f] for f in COLUMNS] for k, v in scores.items()}
            for phase, value in scores.items():
                totals.setdefault(policy, {}).setdefault(phase, Counter()).update(value)
        individuals[str(seed)] = members
        logs[str(seed)] = rows
        if verbose:
            print("complete", seed, flush=True)
    return dict(
        columns=list(COLUMNS), log_columns=list(OUTPUT), totals=totals, people=individuals, log=logs
    )


def header():
    return dict(
        schema="tfcd.habitat.v1",
        protocol=digest(PROTOCOL),
        physical_authority=False,
        seeds=list(SEEDS),
        visits=VISITS,
    )


def audit(doc):
    ensure(doc["header"] == header() and solve() == doc["results"], "unexpected learning trajectory")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = solve(True)
    for policy, phases_ in result["totals"].items():
        print(policy, *[phases_["all"][k] for k in COLUMNS], flush=True)
    with args.output.open("x", encoding="utf-8") as f:
        print(
            json.dumps(
                dict(header=header(), results=result),
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            ),
            file=f,
        )
