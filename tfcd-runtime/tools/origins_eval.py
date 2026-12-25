"""Finite, offline control of common errors and information sources under the frozen audit schedule."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from context_lock_eval import ROOT
from fault_eval import demand, save
from paired_eval import CONTROL, FULL, compare, outcome, tally, tasks

from tfcd.artifacts import digest

PROTOCOL = ROOT / "research/ORIGINS_PROTOCOL.md"
PLAN = "d8ddb9fd864710838ca7c8c5b88097648307b73983918e47b48cce3460aac142"
MODEL = "dual64"
SEED = 25122574
CASES = (
    "independent",
    "common10",
    "common20",
    "common25",
    "common50",
    "common80",
    "common100",
    "pairs",
    "triple",
    "stale_three",
    "stale_one",
)


def panel(kind, world, rep, i):
    demand(kind in CASES and world in ("fixed", "reversing"), "unknown panel")

    def rng(k):
        return np.random.default_rng([SEED, rep, i, k])

    phase = int(rng(1).integers(4))
    plan = set(range(64)) | set(range(phase, 680, 4))
    failures = rng(2).random((680, 5)) < 0.01
    if kind.startswith("common"):
        coupled = rng(3).random(680) < int(kind[6:]) / 100
        failures[coupled] = failures[coupled, :1]
    elif kind.startswith("stale") and world == "reversing":
        failures[160:300, 0] ^= True
        failures[420:560, 0] ^= True
    if kind == "pairs":
        failures = failures[:, [0, 0, 1, 1, 2]]
    if kind in ("triple", "stale_three"):
        failures = failures[:, [0, 0, 0, 1, 2]]
    order = np.argsort(rng(4).random((680, 5)), axis=1, kind="stable")
    # The audit comparator thresholds each value at 0.01, so feed it the already drawn errors.
    noise = (~np.take_along_axis(failures, order, axis=1)).astype(float)
    return plan, noise


def run(item):
    kind, args = item
    return compare(
        args, *panel(kind, *args[2:5]), founders=(MODEL,), school=(MODEL, "knn48"), paired=False, burst=2
    )


def verdicts(schemes):
    def total(name, track="founders/reversing"):
        return schemes[name]["cells"][track + "/" + MODEL + "/own"]["totals"]

    def affordable(name):
        return all(
            5 * total(name, "/".join(key.split("/")[:2]))["votes"] <= 6 * cell["totals"]["votes"]
            for key, cell in schemes["independent"]["cells"].items()
            if key.split("/")[2] == MODEL
        )

    a, b = total("pairs"), total("common20")
    primary = dict(
        independent=schemes["independent"]["passed"][MODEL],
        pairs=schemes["pairs"]["passed"][MODEL],
        lower_error=a["wrong"] * b["queries"] < b["wrong"] * a["queries"],
        budget=affordable("pairs"),
    )
    stale = dict(
        result=schemes["stale_one"]["passed"][MODEL],
        budget=affordable("stale_one"),
        better=total("stale_one")["recovered"] > total("stale_three")["recovered"],
    )
    return dict(
        criteria=primary,
        passed=all(primary.values()),
        source_criteria=stale,
        source_passed=all(stale.values()),
    )


def evaluate(har, folder, workers):
    demand(digest(PROTOCOL) == PLAN and digest(CONTROL) == FULL, "protocol or baseline")
    baseline = json.loads(CONTROL.read_bytes())["cells"]
    folder.mkdir(parents=True, exist_ok=False)
    compile_variant(folder, MODEL)
    jobs = list(tasks(folder.resolve(), har))
    path = folder / "events.jsonl"
    schemes = {}
    n = 0
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        path.open("x", encoding="ascii", newline="\n") as f,
    ):
        for kind in CASES:
            cells = {}
            for job, group in zip(jobs, pool.map(run, ((kind, j) for j in jobs)), strict=True):
                for row in group:
                    tally(cells, row, job[-1])
                    print(
                        json.dumps(dict(scheme=kind, **row), sort_keys=True, separators=(",", ":")),
                        file=f,
                    )
                    n += 1
            gates = outcome(cells, baseline, MODEL, limit_cost=True)
            demand(len(gates) == 20 and len(cells) == 9, "matrix")
            schemes[kind] = dict(cells=cells, checks={MODEL: gates}, passed={MODEL: all(gates.values())})
            print(kind, n, sum(gates.values()), flush=True)
    demand(n == 9900 and digest(PROTOCOL) == PLAN, "incomplete ledger")
    save(
        folder / "origins.json",
        dict(
            protocol=PLAN,
            baseline=FULL,
            har=digest(har),
            trace=digest(path),
            streams=n,
            schemes=schemes,
            **verdicts(schemes),
        ),
    )
    print("Verdicts", verdicts(schemes))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    evaluate(args.har, args.folder, args.workers)
