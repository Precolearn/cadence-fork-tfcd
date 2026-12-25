"""Price rechecking the next proposal after a rejected vote on the same recipient."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from fault_eval import demand
from personal_limit_scores import (
    ARMS,
    LOG,
    PRIOR,
    SETS,
    measure,
    partition,
    read_part,
    report,
    routes,
    schedules,
    simulate,
)
from veto_memory_eval import PARENT, PLAN, ROOT, SHA, SOURCE

from tfcd.artifacts import digest, write

METHODS = ("one", "veto", "repeat", "clear", "pool", "uncapped")
DETAIL = ("rechecked", "correct", "denied", "paid", "past", "direct")


def permitted(schedule, history, rule):
    """All keys are local to the current path. A rejection is a paid current H."""
    demand(rule in METHODS and len(history) < len(schedule), "method")
    if rule == "one":
        return True
    person = schedule[len(history)][1]
    same = [
        bool(a)
        for (_, p), (a, _, _) in zip(schedule[: len(history)], history, strict=True)
        if p == person or rule == "pool"
    ]
    if rule == "repeat":
        return not same
    if rule == "clear":
        return not same or same[-1]
    return all(same)


def count(cases, meta, target, unit, events, first, original, name):
    totals = Counter()
    signature = hashlib.sha256()

    def replay(schedule, truth, method, error=0):
        blocked = []

        def free(past):
            ok = permitted(schedule, past, name)
            if not ok:
                blocked.append(len(past))
            return ok

        price, records = simulate(schedule, truth, method, error, allow=free)
        if not error:
            signature.update(bytes([len(records)]))
            for hit, now, prior in records:
                signature.update(bytes((hit, now, prior)))
            totals["paid"] += sum(j for _, j, _ in records)
            totals["past"] += sum(j for _, _, j in records)
            totals["direct"] += sum(hit and not spent for hit, spent, _ in records)
            totals["denied"] += sum(not a for a, _, _ in records)
            totals["rechecked"] += len(blocked)
            totals["correct"] += sum(int(truth[i]) for i in blocked)
            demand(all(records[j] == (int(truth[j]), 1, 0) for j in blocked), "first vote enough")
        return price, records

    method = "all" if name == "uncapped" else "one"
    results = measure(
        cases, method, unit, meta["population"], target, events, first, original, replay=replay
    )
    clean = results["risk"]["clean"]
    demand(clean["now"] == totals["paid"] and clean["past"] == totals["past"], "cost")
    return dict(**results, clean=[totals[x] for x in DETAIL], signature=signature.hexdigest())


def page(rows, meta, old=None):
    size = meta["population"]
    _, _, needed, part = partition(rows)
    tasks, cover = routes(rows, part, "started", size)
    times, _, _ = schedules(rows, part, meta["origin"])
    cases = [(*task, schedule) for task, schedule in zip(tasks, times, strict=True)]
    demand(min(cover["people"] + cover["cells"]) > 0, "coverage")
    if old is not None:
        demand(
            [old["size"], old["events"], old["paths"], old["required"]]
            == [size, len(rows), len(cases), int(needed[190])],
            "prior panel",
        )
        first = old["first"]
        original = old["original"]
    else:
        prior = report(rows, size)["methods"]
        first = prior["first"]["risk"]["single"]["votes"]
        original = prior["started"]["risk"]["single"]["votes"]
        demand(cover == prior["started"]["coverage"], "admission")
    target = list(map(int, needed))
    methods = {
        m: count(cases, meta, target, part["unit"], len(rows), first, original, m) for m in METHODS
    }
    if old is not None:
        before = old["methods"]["one"]
        demand({k: methods["one"][k] for k in before} == before, "no-veto control")
    return dict(
        events=len(rows),
        size=size,
        paths=len(cases),
        required=target[190],
        first=first,
        original=original,
        methods=methods,
    )


def score(qualified, replay, limit, fresh):
    root = ROOT / "research"
    ev = root / "evidence"
    basis = ev / "personal-limit.json"
    alias = ev / "paired-replay.json"
    record = ev / "qualified-check.json"
    demand(
        digest(record) == LOG
        and digest(alias) == PRIOR
        and digest(root / "PERSONAL_LIMIT_PROTOCOL.md") == PARENT
        and digest(root / "VETO_MEMORY_PROTOCOL.md") == PLAN,
        "provenance",
    )
    prior = json.loads(basis.read_bytes())
    demand(prior["protocol"] == PARENT and prior["prior"] == PRIOR, "predecessor")
    current = json.loads((fresh / "trace.json").read_bytes())
    demand(
        current == dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=current["trials"])
        and set(current["trials"]) == {f"{tag}-{j}" for j in (465, 489) for tag in SETS},
        "new orders",
    )
    panels = {}
    for directory, trace in (
        (qualified, json.loads(record.read_bytes())["trace"]),
        (replay, json.loads(alias.read_bytes())["trace"]),
        (limit, prior["trace"]),
        (fresh, current),
    ):
        demand(json.loads((directory / "trace.json").read_bytes()) == trace, "trace")
        for tag, meta in trace["trials"].items():
            demand(tag not in panels and (tag in prior["panels"]) == (directory != fresh), "blocks")
            if directory == fresh:
                draw = int(tag.rsplit("-", 1)[1])
                demand(
                    meta["draws"] == [draw, draw + 23]
                    and meta["origin"] == draw - 9
                    and meta["population"] == (21 if "-new-" in tag else 30)
                    and meta["ticks"] == 10444800
                    and meta["streams"] == 15360,
                    "cohort",
                )
            raw = read_part(directory / (tag + ".bin.gz"), meta)
            demand((raw[:, 0] < 2).all(), "arms")
            entries = {
                name: page(raw[raw[:, 0] == k], meta, prior["panels"].get(tag, {}).get(name))
                for k, name in enumerate(ARMS)
            }
            panels[tag] = entries
            print(tag, [rec["methods"]["veto"]["saves"] for rec in entries.values()], flush=True)
    demand(len(panels) == 31, "population")
    return dict(
        schema="tfcd.veto-memory.v1",
        protocol=PLAN,
        prior=digest(basis),
        trace=current,
        primary="veto",
        detail=list(DETAIL),
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("qualified", "replay", "limit", "fresh", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "output")
    write(args.out, score(args.qualified, args.replay, args.limit, args.fresh))
