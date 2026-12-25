"""Measure audit spacing on the same confirmed-only native candidates and matched 5NNs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from context_lock_eval import ROOT
from fault_eval import demand, save
from paired_eval import CONTROL, FULL, MAIN, compare, outcome, tally, tasks
from quorum_eval import draw

from tfcd.artifacts import digest

PLAN = "922f8df434782fd98d9d7f025f446f572ac419051266d76a5dabe72a7ea67921"
PROTOCOL = ROOT / "research/SPACING_PROTOCOL.md"
STARTUP_PLAN = "dfb07429b8708752ed639368022789a760bdb6473a9a530107f278b5722cbdeb"
STARTUP = ("base", "front", "spread", "front_only", "spread_only")
NATIVE = ("native", "dual64", MAIN)
SCHEMES = {
    "even": (4, 1, 0),
    "cluster": (8, 2, 0),
    "burst": (4, 1, 2),
    "half": (2, 1, 0),
    "random": (8, 1, 16),
}


def startup(kind, rep, i):
    seed = [25122552, rep, i]
    phase = int(np.random.default_rng([*seed, 1]).integers(4))
    samples = np.random.default_rng([*seed, 2]).random((680, 5))
    plan = set(range(phase, 680, 4))
    if kind.startswith("front"):
        plan.update(range(64))
    elif kind.startswith("spread"):
        other = sorted(set(range(680)) - plan)
        plan.update(other[((2 * j + 1) * len(other)) // 96] for j in range(48))
    demand(kind in STARTUP and len(plan) == (170 if kind == "base" else 218), "invalid startup schedule")
    return plan, samples, 0 if kind.endswith("_only") else 2


def schedule(kind, rep, i):
    if kind in STARTUP:
        return startup(kind, rep, i)
    every, width, burst = SCHEMES[kind]
    seed = [25122516, rep, i]
    phase = int(np.random.default_rng([*seed, 1]).integers(8))
    samples = np.random.default_rng([*seed, 2]).random((680, 5))
    if kind == "random":
        plan, _ = draw(25122517, rep, i)
    else:
        plan = {t for t in range(680) if (t - phase) % every < width}
    return plan, samples, burst


def run(item):
    kind, args = item
    plan, samples, burst = schedule(kind, args[3], args[4])
    return compare(args, plan, samples, founders=NATIVE, paired=False, burst=burst)


def summarize(cells, baseline):
    gates = {v: outcome(cells, baseline, v, limit_cost=True) for v in NATIVE}
    demand(len(cells) == 19 and all(len(g) == 20 for g in gates.values()), "incomplete matrix")
    return dict(cells=cells, checks=gates, passed={v: all(g.values()) for v, g in gates.items()})


def evaluate(har, folder, workers, study="spacing"):
    if study == "startup":
        path, plan, kinds, primary, model = (
            ROOT / "research/STARTUP_PROTOCOL.md",
            STARTUP_PLAN,
            STARTUP,
            "front",
            "dual64",
        )
    else:
        path, plan, kinds, primary, model = PROTOCOL, PLAN, SCHEMES, "burst", MAIN
    demand(digest(path) == plan and digest(CONTROL) == FULL, "protocol or control changed")
    baseline = json.loads(CONTROL.read_bytes())["cells"]
    folder.mkdir(parents=True, exist_ok=False)
    for name in NATIVE:
        compile_variant(folder, name)
    jobs = list(tasks(folder.resolve(), har))
    events = folder / "events.jsonl"
    schemes = {}
    n = 0
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        events.open("x", encoding="ascii", newline="\n") as f,
    ):
        for kind in kinds:
            cells = {}
            for job, group in zip(jobs, pool.map(run, ((kind, j) for j in jobs)), strict=True):
                for row in group:
                    tally(cells, row, job[-1])
                    print(
                        json.dumps(dict(scheme=kind, **row), sort_keys=True, separators=(",", ":")),
                        file=f,
                    )
                    n += 1
                if job[4] == 19:
                    print(kind, *job[1:4], n, flush=True)
            schemes[kind] = summarize(cells, baseline)
            print(kind, schemes[kind]["passed"], flush=True)
    demand(n == 11100 and digest(path) == plan, "ledger incomplete or rules changed")
    save(
        folder / (study + ".json"),
        dict(
            protocol=plan,
            baseline=FULL,
            har=digest(har),
            trace=digest(events),
            streams=n,
            schemes=schemes,
            passed=schemes[primary]["passed"][model],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--study", choices=("spacing", "startup"), default="spacing")
    args = cli.parse_args()
    evaluate(args.har, args.folder, args.workers, args.study)
