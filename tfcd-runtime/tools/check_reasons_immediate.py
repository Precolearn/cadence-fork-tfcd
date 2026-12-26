"""Audit the 15 write policies using a bit table and sealed states, without instrumentation."""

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
from check_switch_confirm import BATCH, CHOICE
from check_switch_immediate import ORDER, fixed_source
from context_lock_build import build

from tfcd.artifacts import digest

PLAN = ROOT / "research/WRITE_REASONS_PROTOCOL.md"
PRIOR = ROOT / "research/evidence/switch-outage.json"
POLICIES = ["m7", "n4", "m0", "m1", "m2", "m3", "m4", "m5", "m6", "n0", "n1", "n2", "n3", "n5", "n6"]
STARTS = ORDER + BATCH


def codewords(name):
    check(name in POLICIES, "unknown name")
    negative = int(name[1])
    positive = 7 if name[0] == "n" else negative
    return negative, positive


def source(name):
    neg, pos = codewords(name)
    text, control = fixed_source(CHOICE)
    initial = (
        "if weak || self.ans.mode == 1 || self.votes(self.context, &self.last_key, enabled)[a] < 0.2"
    )
    check(text.count(initial) == 1, "unique insertion")
    block = f"""let score = self.votes(self.context, &self.last_key, enabled)[a];
        let flag = u8::from(weak) + 2*u8::from(self.ans.mode == 1) + 4*u8::from(score < 0.2);
        let rules = [{neg}u8, {pos}u8];
        if (flag & rules[reward as usize]) != 0"""
    return text.replace(initial, block), control


def verify(har, report, workers):
    check(1 <= workers <= 8, "workers")
    data = read(har)[0]
    cells = {}
    with TemporaryDirectory() as d:
        root = Path(d)
        for name in POLICIES:
            build(root / name, *source(name))
        jobs = [(root, n, data) for n in STARTS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for label, item in pool.map(partial(audit_batch, keys=POLICIES), jobs):
                cells[label] = item
                print(label, flush=True)
    check(len({v for cell in cells.values() for v in cell["inputs"]}) == 4000, "input overlap")
    actual = json.loads(report.read_bytes())
    for key, cell in cells.items():
        check(cell == actual["cells"][key], "order " + key)
    check(
        actual
        == dict(
            schema="tfcd.reasons-now.v1",
            protocol=digest(PLAN),
            parent=digest(PRIOR),
            har=digest(har),
            fields=FIELDS,
            order=BASIS + POLICIES,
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
    print("Verified all 120,000 sealed immediate trajectories on 4,000 paired training draws.")
