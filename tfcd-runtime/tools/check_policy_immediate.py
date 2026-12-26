"""Check the eight locked candidates using independent clause tables and sealed states."""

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
from check_reasons_immediate import STARTS
from check_reasons_immediate import source as original
from context_lock_build import build

from tfcd.artifacts import digest

PLAN = ROOT / "research/POLICY_CHECK_PROTOCOL.md"
PRIOR = ROOT / "research/evidence/write-reasons.json"
PANEL = ROOT / "research/evidence/negative-split.json"
POLICIES = ["local5", "local7", "vote5", "vote7", "fast5", "fast7", "gap5", "gap7"]


def panel(key):
    index = 250 if key.endswith("5") else 254
    variable = {"local": "local_against", "vote": "vote_low", "fast": "fast_high", "gap": "gap_low"}[
        key[:-1]
    ]
    return f"{index}/{variable}"


def settings():
    book = json.loads(PANEL.read_bytes())["panels"]
    result = {}
    for tag in POLICIES:
        current = book[panel(tag)]
        value = None
        if not tag.startswith("local"):
            a, b = sorted(current["passed"], key=lambda t: (t[0] - t[1], t[0]))[0]
            value = (a + b) / 2
            check(a <= value < b, "widest")
        check(value == current["midpoint"], "fixed parameter")
        result[tag] = value
    return result


def source(name):
    check(name in POLICIES, "key")
    value = settings()[name]
    text, ctl = original("n4")
    before = "self.fallback.add(obs, a, reward);"
    marker = "let rules = [4u8, 7u8];\n        if (flag & rules[reward as usize]) != 0"
    check(text.count(before) == 1 and text.count(marker) == 1, "sites")
    if value is None:
        text = text.replace(
            before, "let prior = self.fallback.votes(&self.last_key[..4]);\n        " + before
        )
    choice = {
        "local": "prior[a]<=prior[1-a]",
        "vote": f"self.last_votes[a]<={value}",
        "fast": f"self.fast>{value}",
        "gap": f"self.last_votes[a]-self.fast<={value}",
    }[name[:-1]]
    bits = 250 if name[-1] == "5" else 254
    rule = f"""let ok = match (reward,flag) {{
            (true,k) => k!=0,
            (false,1) => {choice},
            (false,k) => ({bits}u8>>k)&1==1,
        }};
        if ok"""
    return text.replace(marker, rule), ctl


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
            schema="tfcd.policy-now.v1",
            protocol=digest(PLAN),
            parent=digest(PRIOR),
            settings=settings(),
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
    print("Verified all 64,000 sealed immediate trajectories on 4,000 paired training draws.")
