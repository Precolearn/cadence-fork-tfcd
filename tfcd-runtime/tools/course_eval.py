"""A matched comparison on costly motor refreshes. Execution and replay are separated."""

import argparse
import json
import lzma
import shutil
from collections import Counter
from pathlib import Path

import station_trace as trace

from tfcd.artifacts import digest, write
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.seasons import season
from tfcd.stations import active, step
from tfcd.trace import ensure

SEEDS = range(20500, 20512)
RULES = {"A": (1, False), "B": (1, True), "C": (3, True)}
GOALS = 30
LIMIT = 1600


def order(n, repeat):
    methods = list(RULES)
    start = n % len(methods)
    names = methods[start:] + methods[:start]
    return names if repeat == 1 else names[::-1]


def inputs():
    return trace.sources("tools/course_eval.py", "research/COURSE_PROTOCOL.md")


def exercise(folder, seed, mode):
    batch, exact = RULES[mode]
    folder.mkdir(mode=0o700)
    root = folder / "agent"
    initialize(root)
    with journal(root) as writer, lzma.open(folder / "commits.xz", "xb", preset=0) as record:
        proxy = trace.Tap(writer)
        lab = Lab(proxy, seed)
        summary = []
        for _ in range(LIMIT):
            event, o = step(lab, batch=batch, exact=exact)
            m = lab.mind
            ready = m.live if m.live and m.ready(m.live) else None
            summary.append([o, m.trial_budget, ready])
            proxy.dump(record)
            if event and active(lab).total == GOALS:
                break
    write(folder / "rows.json", summary)


def check_run(folder, seed, mode):
    checker = trace.Reader(seed, False, *RULES[mode])
    metadata = json.loads((folder / "rows.json").read_bytes())
    with lzma.open(folder / "commits.xz", "rb") as log:
        for row in metadata:
            ensure(checker.book.total < GOALS, "extra orders")
            checker.check(trace.extract(log), *row)
        ensure(not log.read(1), "trailing data")
    d = checker.stats()
    ensure(d["decisions"] <= LIMIT and (d["decisions"] == LIMIT or d["tasks"] == GOALS), "wrong ending")
    ensure(checker.last.encode() == (folder / "agent/state").read_bytes(), "wrong tail")
    counts = Counter()
    wrong = {}
    for key, page in checker.book.pages.items():
        site = season(seed, key, checker.book.shifts[key])
        counts.update(trace.assess(page, site))
        cells = trace.truth(page.book.chart, site)
        if cells != ():
            wrong[key] = list(cells) if cells else None
    return dict(
        seed=seed,
        mode=mode,
        summary=d,
        hypothetical=dict(counts),
        wrong=wrong,
        receipts=digest(folder / "commits.xz"),
        rows=digest(folder / "rows.json"),
    )


def summarize(rows):
    groups = {}
    for mode in RULES:
        rows_m = [v for v in rows if v["mode"] == mode]
        data = [v["summary"] for v in rows_m]
        totals = {
            k: sum(d[k] for d in data)
            for k in (
                "reserved",
                "recall",
                "tasks",
                "turns",
                "decisions",
                "incomplete",
                "writes",
                "durable",
                "short",
                "requests",
                "inspections",
            )
        }
        for key in ("orientation", "walk"):
            totals[key] = sum(d[key]["total"] for d in data if d[key])
            totals[key + "_n"] = sum(d[key]["n"] for d in data if d[key])
        groups[mode] = dict(
            **totals,
            peak=max(d["peak"] for d in data),
            answers=dict(sum((Counter(r["hypothetical"]) for r in rows_m), Counter())),
            incorrect=sum(bool(v["wrong"]) for v in rows_m),
        )
    matched = 0
    benefit = Counter()
    for seed in SEEDS:
        members = {v["mode"]: v["summary"] for v in rows if v["seed"] == seed}
        ensure(set(members) == set(RULES), "missing comparison")
        if (
            all(v["tasks"] == GOALS for v in members.values())
            and len({v["orders"] for v in members.values()}) == 1
        ):
            matched += 1
            for m in "BC":
                if members[m]["orientation"]["total"] < members["A"]["orientation"]["total"]:
                    benefit[m] += 1
    return dict(matched=matched, saved_on=dict(benefit), groups=groups)


def audit(doc, archive=None):
    repeat = doc["run"]
    ensure(
        doc["schema"] == "tfcd.course.v1" and repeat in (1, 2) and doc["sources"] == inputs(),
        "course inputs",
    )
    expected = [(s, method) for n, s in enumerate(SEEDS) for method in order(n, repeat)]
    rows = doc["rows"]
    ensure([(r["seed"], r["mode"]) for r in rows] == expected, "unbalanced order")
    ensure(summarize(rows) == doc["summary"], "changed route statistics")
    for r in rows:
        d = r["summary"]
        ensure(
            d["tasks"] <= GOALS
            and d["reserved"] % 1800 == 0
            and d["turns"] + d["incomplete"] == d["decisions"]
            and sum(r["hypothetical"].values()) == 192
            and d["peak"] <= trace.MAX_RECORD,
            "course accounting",
        )
        if archive:
            target = archive / f"{r['seed']}-{r['mode']}"
            ensure(check_run(target, r["seed"], r["mode"]) == r, "course replay failed")
    if archive:
        ensure(doc == json.loads((archive / "report.json").read_bytes()), "changed course record")
        for key, value in doc["runtime"].items():
            ensure(digest(archive / Path(key).name) == value, "different host file")


def run(folder, repeat):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    code = inputs()
    runtime = trace.runtime()
    for path in runtime:
        shutil.copyfile(trace.ROOT / path, folder / Path(path).name)
    rows = []
    for n, seed in enumerate(SEEDS):
        for mode in order(n, repeat):
            current = folder / f"{seed}-{mode}"
            exercise(current, seed, mode)
            rows.append(check_run(current, seed, mode))
        print(
            "verified",
            seed,
            [(r["mode"], r["summary"]["orientation"]["total"]) for r in rows[-3:]],
            flush=True,
        )
    data = dict(
        schema="tfcd.course.v1",
        run=repeat,
        sources=code,
        runtime=runtime,
        rows=rows,
        summary=summarize(rows),
    )
    ensure(trace.runtime() == runtime, "runtime changed during experiment")
    audit(data)
    write(folder / "report.json", data)
    print(data["summary"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("run", type=int, choices=(1, 2))
    flags = p.parse_args()
    run(flags.out, flags.run)
