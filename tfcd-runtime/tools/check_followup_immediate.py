"""Check one point per remaining region using independent clause tables and sealed states."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from check_bank_count import FIELDS
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_margin_immediate import BASIS, audit_batch
from check_policy_immediate import panel, settings
from check_policy_immediate import source as previous
from check_reasons_immediate import STARTS
from context_lock_build import build

from tfcd.artifacts import digest

PLAN = ROOT / "research/CUT_FOLLOWUP_PROTOCOL.md"
PRIOR = ROOT / "research/evidence/cut-elimination.json"
HELD = list(range(2027080101, 2027086501, 100))
SEEDS = STARTS + HELD


def representatives(survivors):
    result = {}
    for base in ("5", "7"):
        for term in ["vote", "fast", "gap"]:
            label = term + base
            category = panel(label)
            prev = -33
            for j, (lo, hi) in enumerate(survivors[category]):
                check(-32 <= lo < hi <= 32 and prev < lo, "connected")
                val = 0.5 * (lo + hi)
                if val == hi:
                    val = lo
                check(lo <= val < hi, "midpoint")
                result[f"{label}-{j}"] = [category, lo, hi, val]
                prev = hi
    return result


def points():
    return representatives(json.loads(PRIOR.read_bytes())["surviving"])


def source(name):
    base = name.split("-")[0]
    code, ctl = previous(base)
    literal = str(settings()[base])
    value = points()[name][3]
    check(code.count(literal) == 1, "fixed cut location")
    return code.replace(literal, repr(value)), ctl


def verify(har, report, workers):
    check(1 <= workers <= 8, "workers")
    data = read(har)[0]
    keys = list(points())
    cells = {}
    with TemporaryDirectory() as d:
        root = Path(d)
        for name in keys:
            build(root / name, *source(name))
        jobs = [(root, n, data) for n in SEEDS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for label, item in pool.map(partial(audit_batch, keys=keys), jobs):
                cells[label] = item
                print(label, flush=True)
    check(len({v for cell in cells.values() for v in cell["inputs"]}) == 5280, "input overlap")
    actual = json.loads(report.read_bytes())
    for key, cell in cells.items():
        check(cell == actual["cells"][key], "order " + key)
    check(
        actual
        == dict(
            schema="tfcd.followup-now.v1",
            protocol=digest(PLAN),
            parent=digest(PRIOR),
            points=points(),
            har=digest(har),
            fields=FIELDS,
            order=BASIS + keys,
            cells=cells,
        ),
        "immediate",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.har, opt.report, opt.workers)
    print("Verified all 52,800 sealed immediate trajectories on 5,280 paired training draws.")
