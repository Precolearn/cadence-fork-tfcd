"""Held graph alignments, false analogies, strict per-station evidence and rejection."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from tfcd.artifacts import digest, write
from tfcd.recipes import ACCEPT, ALL, COUNT, LEGAL, RULES, SLOTS, Notebook, Question
from tfcd.relations import Parallels, propose, witnesses
from tfcd.trace import ensure
from tfcd.workrooms import room

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "research/RECIPE_PROTOCOL.md",
    "src/tfcd/recipes.py",
    "src/tfcd/relations.py",
    "src/tfcd/workrooms.py",
    "tools/recipe_eval.py",
)
SEEDS = range(10000, 10320)
CASES = ("same", "edge", "other")
POLICIES = ("local", "empty", "borrow")
COSTS = (8, 16, 24, 32, 40, 48)
CODES = tuple(sum(1 << m for m in range(256) if ACCEPT[m] >> r & 1) for r in range(len(RULES)))
DOMAINS = tuple(sum(1 << m for m in range(256) if not m >> p & 1) for p in SLOTS)
MASK = (1 << 256) - 1


def canonical(data):
    return (
        json.dumps(
            data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        + b"\n"
    )


def reference(machine):
    names = [None] * COUNT
    for key in SLOTS:
        light = machine.sample(key, ALL)
        ensure(names[light.lamp] is None, "nonunique lamp")
        names[light.lamp] = key
    return tuple(sum(1 << i for i in range(256) if machine.sample(button, i)) for button in names)


@lru_cache(maxsize=4096)
def votes(bits):
    ensure(bits > 0, "empty rule")
    yes = MASK
    no = MASK
    while bits:
        low = bits & -bits
        rule = CODES[low.bit_length() - 1]
        yes &= rule
        no &= ~rule
        bits ^= low
    return yes, no


def judge(support, truth):
    correct = wrong = 0
    for options, domain, expected in zip(support, DOMAINS, truth, strict=True):
        yes, no = votes(options)
        correct += (((yes & expected) | (no & ~expected)) & domain).bit_count()
        wrong += (((yes & ~expected) | (no & expected)) & domain).bit_count()
    return [correct, wrong, 1024 - correct - wrong]


def exercise(machine, truth, policy, teacher=None):
    book = Notebook()
    trace = []
    results = []
    shared = []
    initial = None
    for i in range(401):
        hypotheses = Parallels.find(teacher, book)
        if i in COSTS:
            own = hypotheses.support(book, provisional=False)
            results.append(judge(own, truth))
            if teacher:
                shared.append(judge(hypotheses.support(book, provisional=True), truth))
            if i == COUNT:
                initial = len(hypotheses.matches)
        if book.chart is not None:
            break
        if policy == "empty" and COUNT <= i < 2 * COUNT:
            question = Question(i - COUNT, 0, 0, 0)
        else:
            question = propose(book, hypotheses)
        ensure(question is not None, "premature stop")
        key, mask = question.key, question.mask
        flash = machine.sample(key, mask)
        ensure(not book.learn(key, mask, flash, i + 1), "stationary contradiction")
        trace.append([key, mask, int(flash is not None), int(question.borrowed)])
    ensure(book.chart is not None and len(trace) <= 400, "unresolved graph")
    rebuilt = Notebook.read(json.loads(canonical(book.pack())), len(trace))
    accepted = Parallels().support(rebuilt, provisional=False)
    reward = judge(accepted, truth)
    ensure(rebuilt == book and reward == [1024, 0, 0], "changed after loading")
    for _ in range(len(COSTS) - len(results)):
        results.append(reward)
        if teacher:
            shared.append(reward)
    return book, dict(
        n=len(trace),
        trials=trace,
        evidence=sum(len(s.evidence) for s in book.switches.values()),
        checks=results,
        guess=shared,
        initial=initial,
        align=len(hypotheses.matches),
        memory=len(canonical(book.pack())) - 1,
        proof=hashlib.sha256(canonical(book.pack())).hexdigest(),
    )


def immunity():
    rows = pairs = visits = 0
    for lamp in SLOTS:
        legal = [r for r in range(len(RULES)) if LEGAL[lamp] >> r & 1]
        ensure(len(legal) == 50, "expected local rule count")
        for original in legal:
            evidence = witnesses(lamp, original)
            rows += 1
            visits += len(evidence)
            for rival in legal:
                if rival != original:
                    ensure(
                        any((CODES[original] ^ CODES[rival]) >> mask & 1 for mask in evidence),
                        "hidden edge",
                    )
                    pairs += 1
    return dict(positions=rows, tests=visits, alternatives=pairs)


def nonmonotone():
    world = room(200, "track")
    source, run = exercise(world, reference(world), "local")
    lamp = world.lamps[0]
    slot = source.at(lamp)
    tested = {m for k, m, _, _ in run["trials"] if k == slot.key}
    # A controlled, intentionally adversarial exception at a never-tested input.
    mask = next(m for m in range(1, 256) if not m >> lamp & 1 and m not in tested)
    ensure(slot.known == 0 and world.sample(slot.key, mask) is not None, "must be unconditional")
    changed = source.learn(slot.key, mask, None, run["n"] + 1)
    ensure(changed and slot.known is None and slot.epoch == 1, "missed counterexample")
    return dict(
        seed=200,
        key=slot.key,
        mask=mask,
        prior="unconditional",
        tested=sorted(tested),
        suspended=changed,
        remaining=slot.choices.bit_count(),
    )


def instance(seed):
    src = room(seed, "track")
    origin, learned = exercise(src, reference(src), "local")
    result = {}
    for mode in CASES:
        target = room(seed, "tanks", int(mode == "edge"), independent=mode == "other")
        truth = reference(target)
        old = Parallels().support(origin, provisional=False)
        scores = judge(old, truth)
        rows = {}
        dest = None
        for strategy in POLICIES:
            dest, row = exercise(target, truth, strategy, origin if strategy == "borrow" else None)
            rows[strategy] = row
        match = Parallels.find(origin, dest)
        unmarked = 0
        if mode == "same":
            for role, left in enumerate(src.lamps):
                options = match.meanings(left)
                ensure(target.lamps[role] in options, "lost true role")
                unmarked += int(not origin.at(left).identity.mark and len(options) == 1)
        ensure(rows["borrow"]["initial"] == 120, "missing candidate permutation")
        result[mode] = dict(runs=rows, copy=scores, unmarked=unmarked)
    return dict(seed=seed, training=learned, cases=result)


def costs(values):
    z = sorted(values)
    return dict(n=len(z), total=sum(z), low=z[0], q50=z[(len(z) - 1) // 2], high=z[-1])


def compared(values, baseline):
    diffs = [x - y for x, y in zip(values, baseline, strict=True)]
    return dict(
        saved=-sum(diffs),
        wins=sum(k < 0 for k in diffs),
        ties=diffs.count(0),
        losses=sum(k > 0 for k in diffs),
    )


def summarize(records):
    def pack(records):
        return [sum(x) for x in zip(*records, strict=True)]

    def groups(group):
        result = {}
        base = [v["runs"]["local"]["n"] for v in group]
        for policy in POLICIES:
            trials = [v["runs"][policy] for v in group]
            duration = [trial["n"] for trial in trials]
            entry = dict(
                cost=costs(duration),
                relative=compared(duration, base),
                bytes=costs(trial["memory"] for trial in trials),
                retained=costs(trial["evidence"] for trial in trials),
                checkpoints=[pack(t["checks"][i] for t in trials) for i in range(len(COSTS))],
            )
            if policy == "borrow":
                entry["copied"] = [pack(t["guess"][i] for t in trials) for i in range(len(COSTS))]
                entry["matches"] = costs(t["align"] for t in trials)
                entry["compatible"] = sum(t["align"] > 0 for t in trials)
                entry["matches_multiple"] = sum(t["align"] > 1 for t in trials)
            result[policy] = entry
        return dict(
            runs=result, copy=pack(v["copy"] for v in group), translated=sum(v["unmarked"] for v in group)
        )

    ensure([v["seed"] for v in records] == list(SEEDS), "coverage")
    return dict(
        schema="tfcd.recipes.v1",
        source={k: digest(ROOT / k) for k in FILES},
        total=len(SEEDS),
        budgets=list(COSTS),
        bounds=immunity(),
        exception=nonmonotone(),
        training=costs(v["training"]["n"] for v in records),
        cases={name: groups([v["cases"][name] for v in records]) for name in CASES},
    )


def audit(doc, archive=None):
    ensure(
        doc["schema"] == "tfcd.recipes.v1"
        and doc["source"] == {k: digest(ROOT / k) for k in FILES}
        and doc["bounds"] == immunity()
        and doc["exception"] == nonmonotone()
        and doc["total"] == len(SEEDS)
        and doc["budgets"] == list(COSTS),
        "recipe inputs",
    )
    for case in CASES:
        d = doc["cases"][case]
        ensure(sum(d["copy"]) == len(SEEDS) * 1024 and d["copy"][2] == 0, "index copy")
        for policy in POLICIES:
            data = d["runs"][policy]
            ensure(
                data["cost"]["n"] == len(SEEDS)
                and 8 < data["cost"]["low"] <= data["cost"]["high"] <= 400
                and data["relative"]["saved"]
                == d["runs"]["local"]["cost"]["total"] - data["cost"]["total"],
                "costs",
            )
            for key in ("checkpoints", "copied") if policy == "borrow" else ("checkpoints",):
                items = data[key]
                ensure(
                    len(items) == len(COSTS)
                    and all(min(k) >= 0 and sum(k) == len(SEEDS) * 1024 for k in items),
                    "scores",
                )
                if key == "checkpoints":
                    ensure(all(v[1] == 0 for v in items), "eliminated ground truth")
        if case == "same":
            ensure(
                d["runs"]["borrow"]["compatible"] == len(SEEDS)
                and 0 <= d["translated"] <= 5 * len(SEEDS),
                "homologous chart",
            )
    if archive:
        target = archive / "trials.jsonl"
        ensure(digest(target) == doc["sha256"], "changed interventions")
        records = []
        with target.open("rb") as file:
            for seed in SEEDS:
                row = instance(seed)
                ensure(file.readline() == canonical(row), f"changed test {seed}")
                records.append(row)
            ensure(not file.read(1), "unexplained trailing data")
        ensure(
            {**summarize(records), "sha256": digest(target)}
            == doc
            == json.loads((archive / "report.json").read_bytes()),
            "changed graph summary",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = args.out / "trials.jsonl"
    records = []
    with path.open("xb") as file:
        for seed in SEEDS:
            row = instance(seed)
            file.write(canonical(row))
            records.append(row)
            if len(records) % 40 == 0:
                print("reconstructed", len(records), flush=True)
    report = {**summarize(records), "sha256": digest(path)}
    audit(report)
    write(args.out / "report.json", report)
    for label, data in report["cases"].items():
        print(
            label,
            [data["runs"][k]["cost"]["total"] for k in POLICIES],
            data["runs"]["borrow"]["relative"],
        )
