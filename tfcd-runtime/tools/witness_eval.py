"""Bounded fresh inquiries after latent changes. Independent grading by reachability."""

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

import station_trace as trace

from tfcd.artifacts import digest, write
from tfcd.materials import explain
from tfcd.recipes import ALL, SLOTS, Notebook, members
from tfcd.trace import ensure
from tfcd.witness import LIMIT, Finding, Goal, Reading, next_test
from tfcd.workrooms import room

SEEDS = range(33000, 33128)
CASES = ("still", "one", "other")
POLICIES = ("memory", "last", "forward", "proof")
Q = tuple(Goal("tanks", i, 0 if b < 0 else 1 << b) for i in SLOTS for b in (-1, *SLOTS) if b != i)
RESULTS = ("shortest", "longer", "correct_no", "false_yes", "false_no", "abstain")


def seal():
    return trace.sources(
        "src/tfcd/witness.py",
        "src/tfcd/confirm.py",
        "tools/witness_eval.py",
        "research/WITNESS_PROTOCOL.md",
    )


def educate(site):
    book = Notebook()
    k = 0
    while not book.chart:
        k += 1
        ensure(k <= 400, "convergence")
        q = book.ask()
        ensure(not book.learn(q.key, q.mask, site.sample(q.key, q.mask), k), "unstable training")
    ensure(trace.truth(book.chart, site) == (), "incorrect initial chart")
    return book, k


def clone(book):
    new = Notebook()
    for key, slot in book.switches.items():
        item = copy.copy(slot)
        item.evidence = list(item.evidence)
        new.switches[key] = item
    return new


def prove(book, goal, site, tick):
    observations = ()
    challenges = 0
    for _ in range(LIMIT + 1):
        idea = next_test(book, goal, observations)
        if isinstance(idea, Finding):
            ensure(idea.substantiated(goal, observations), "unsupported response")
            return (idea.tag, idea.steps), observations, challenges
        key = book.at(idea.lamp).key
        event = site.sample(key, idea.mask)
        tick += 1
        challenges += int(book.learn(key, idea.mask, event, tick))
        observations += (Reading(idea.lamp, idea.mask, event is not None),)
    raise ValueError("over budget")


def memory(book, goal):
    tag, plan = explain(book, goal.lamp, blocked=goal.forbidden)
    return tag, plan.steps if plan else ()


def last(baseline, book, goal, site):
    tag, route = baseline
    if tag == "unknown":
        return baseline, (), 0
    stock = sum(1 << i for i in route[:-1]) if route else ALL & ~(goal.forbidden | 1 << goal.lamp)
    test = Reading(goal.lamp, stock, site.sample(book.at(goal.lamp).key, stock) is not None)
    mismatch = test.ok != (tag == "yes")
    return (("unknown", ()) if mismatch else baseline), (test,), int(mismatch)


def forward(book, goal, site):
    order = [goal.lamp, *[i for i in SLOTS if i != goal.lamp]]
    stock = 0
    steps = []
    receipts = []
    tried = set()
    while True:
        prior = stock
        for i in order:
            if (stock | goal.forbidden) & (1 << i):
                continue
            if (i, stock) in tried:
                continue
            if len(receipts) == LIMIT:
                return ("unknown", ()), tuple(receipts), 0
            ok = site.sample(book.at(i).key, stock) is not None
            tried.add((i, stock))
            receipts.append(Reading(i, stock, ok))
            if ok:
                steps.append(i)
                stock |= 1 << i
                if i == goal.lamp:
                    return ("yes", tuple(steps)), tuple(receipts), 0
        if prior == stock:
            return ("no", ()), tuple(receipts), 0


def score(goal, site, answer):
    tag, steps = answer
    needed = trace.alternatives(site).get((next(iter(members(goal.forbidden)), -1), goal.lamp))
    if tag == "unknown":
        return "abstain"
    if tag == "no":
        return "correct_no" if needed is None else "false_no"
    ensure(tag == "yes" and steps and steps[-1] == goal.lamp, "answer shape")
    stock = 0
    pads = {signal.lamp: k for k, signal in enumerate(site.ports)}
    for v in steps:
        if (stock | goal.forbidden) & (1 << v) or not site.sample(pads[v], stock):
            return "false_yes"
        stock |= 1 << v
    ensure(needed is not None and len(steps) >= needed, "reachable in fewer than minimum")
    return "shortest" if len(steps) == needed else "longer"


def log(goal, site, result):
    answer, events, count = result
    compact = [[e.lamp, e.mask, int(e.ok)] for e in events]
    return [score(goal, site, answer), list(answer[1]), compact, count]


def situation(initial, k, site, seed):
    rows = []
    for goal in Q:
        baseline = memory(initial, goal)
        problem = [
            (baseline, (), 0),
            last(baseline, initial, goal, site),
            forward(initial, goal, site),
            prove(clone(initial), goal, site, k),
        ]
        rows.append([log(goal, site, rec) for rec in problem])
    sequence = list(range(len(Q)))
    random.Random(seed + 1601).shuffle(sequence)
    paths = []
    book = clone(initial)
    for index in sequence:
        goal = Q[index]
        before = score(goal, site, memory(book, goal))
        answer = log(goal, site, prove(book, goal, site, k))
        k += len(answer[2])
        paths.append([index, before, answer])
    return dict(
        rows=rows,
        series=paths,
        restored=trace.truth(book.chart, site) == (),
        final=[score(goal, site, memory(book, goal)) for goal in Q],
    )


def record(seed):
    source = room(seed, "tanks")
    initial, k = educate(source)
    options = [source, room(seed, "tanks", 1), room(seed, "tanks", independent=True)]
    ensure(all(v.ports == source.ports and v.sites == source.sites for v in options), "changed names")
    ensure(len(trace.truth(initial.chart, options[1])) == 1, "unexpected change count")
    return dict(
        seed=seed,
        training=k,
        cases={key: situation(initial, k, site, seed) for key, site in zip(CASES, options, strict=True)},
    )


def many_voices(choices):
    tally = Counter(choices)
    return {k: tally[k] for k in RESULTS}


def accounting(rows):
    rows = list(rows)
    return dict(
        metrics=many_voices(row[0] for row in rows),
        tests=trace.q95([len(row[2]) for row in rows]),
        conflicts=sum(row[3] for row in rows),
    )


def totals(collection):
    summary = {}
    for name in CASES:
        samples = [s["cases"][name] for s in collection]
        full = {
            rule: accounting(v[j] for sample in samples for v in sample["rows"])
            for j, rule in enumerate(POLICIES)
        }
        stale = [q for sample in samples for q in sample["rows"] if q[0][0].startswith("false")]
        conditional = {rule: accounting(q[j] for q in stale) for j, rule in enumerate(POLICIES)}
        series = []
        for start in range(0, len(Q), 16):
            group = [row for sample in samples for row in sample["series"][start : start + 16]]
            series.append(
                dict(before=many_voices(v[1] for v in group), after=accounting(v[2] for v in group))
            )
        summary[name] = dict(
            per_query=full,
            stale=conditional,
            continuing=series,
            restored=sum(d["restored"] for d in samples),
            final=many_voices(k for s in samples for k in s["final"]),
        )
    return summary


def outside():
    # A latent inhibitor violates the premise that more material never hurts.
    effect = Finding("no", excluded=128)
    goal = Goal("tanks", 7, 0)

    def lamp(state):
        return not (state & 1)

    events = (Reading(7, 127, lamp(127)),)
    ensure(effect.substantiated(goal, events) and lamp(0), "expected failed assumption")
    return dict(maximum=127, observed=lamp(127), claim=effect.tag, possible_empty=lamp(0))


def audit(doc, folder=None):
    ensure(
        doc["inputs"] == seal()
        and doc["schema"] == "tfcd.witness.v1"
        and doc["outside"] == outside()
        and doc["count"] == len(SEEDS)
        and doc["limit"] == LIMIT
        and len(Q) == 64,
        "witness protocol",
    )
    for name in CASES:
        block = doc["cases"][name]
        for k, row in block["per_query"].items():
            counts = row["metrics"]
            ensure(
                sum(counts.values()) == len(Q) * len(SEEDS) == row["tests"]["n"]
                and row["tests"]["high"] <= LIMIT,
                "test count",
            )
            if k in ("forward", "proof"):
                ensure(not counts["false_yes"] and not counts["false_no"], "invalid live explanation")
            if name == "still" and k == "proof":
                ensure(not counts["abstain"] and not counts["longer"], "old chart unable to certify")
        ensure(sum(block["final"].values()) == len(Q) * len(SEEDS), "missing final check")
        for g in block["continuing"]:
            tests = g["after"]
            ensure(
                sum(g["before"].values()) == sum(tests["metrics"].values()) == 16 * len(SEEDS)
                and not tests["metrics"]["false_yes"]
                and not tests["metrics"]["false_no"],
                "online comparison",
            )
    if folder:
        target = folder / "questions.jsonl"
        ensure(
            doc["trace"] == digest(target) and doc == json.loads((folder / "report.json").read_bytes()),
            "changed answers",
        )
        rebuilt = []
        with target.open("rb") as data:
            for k in SEEDS:
                case = record(k)
                ensure(trace.canonical(case) == data.readline(), "different trial")
                rebuilt.append(case)
            ensure(not data.read(1), "extra trial")
        ensure(totals(rebuilt) == doc["cases"], "different totals")


def collect(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = folder / "questions.jsonl"
    summary = []
    contract = seal()
    with target.open("xb") as file:
        for seed in SEEDS:
            row = record(seed)
            file.write(trace.canonical(row))
            summary.append(row)
            if len(summary) % 16 == 0:
                print("checked", len(summary), flush=True)
    report = dict(
        schema="tfcd.witness.v1",
        count=len(SEEDS),
        outside=outside(),
        limit=LIMIT,
        inputs=contract,
        trace=digest(target),
        cases=totals(summary),
    )
    audit(report)
    write(folder / "report.json", report)
    for name, group in report["cases"].items():
        print(
            name,
            {
                k: (
                    s["metrics"]["false_yes"] + s["metrics"]["false_no"],
                    s["metrics"]["abstain"],
                    s["tests"]["total"],
                )
                for k, s in group["per_query"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    collect(p.parse_args().folder)
