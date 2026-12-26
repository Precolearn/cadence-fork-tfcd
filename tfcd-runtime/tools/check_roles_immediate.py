"""Rebuild each role from the dual gate and remeasure every order using sealed ring offsets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from capacity_build import sources
from check_bank_count import FIELDS, LEGACY, NEW
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_margin_immediate import BASIS, HELD, audit_batch
from context_lock_build import build

from tfcd.artifacts import digest

MODES = ["LLL", "LLH", "LHL", "LHH", "HLL", "HLH", "HHL", "HHH"]
BASES = LEGACY + NEW + HELD
FRESH = list(range(2027060101, 2027063301, 100))
PROTOCOL = ROOT / "research/CONFLICT_ROLES_PROTOCOL.md"
GRID = ROOT / "research/evidence/margin-grid.json"


def actor_source(key):
    check(key in MODES, "roles")
    actor, control = sources("dual64")
    code = actor.replace("Hot<64>; 3", "Hot<96>; 2").replace("Hot::ZERO; 3", "Hot::ZERO; 2")
    code = (
        code.replace("self.count < 3", "self.count < 2")
        .replace("&mut self.context, 2", "&mut self.context, 1")
        .replace("&mut self.count, 3", "&mut self.count, 2")
    )
    # Keep the old high comparison (including its cold override). Add only the
    # low predicate. Test the same feedback with separate signs for each reward.
    low = "let weak = if reward { self.last_votes[a] < -0.2 } else { self.last_votes[a] > 0.2 };"
    flag = ["weak" if token == "L" else "wrong" for token in key]
    code = code.replace(
        "if wrong && (self.slow < 0.03 || self.fast >= 1.1) {",
        f"{low}\n        let decisions = (weak,wrong);\n        if {flag[2]} && (self.fast >= 1.01 || self.slow < 0.03) {{",
    ).replace("if wrong || self.ans", f"if {flag[0]} || self.ans")
    end = "\n        wrong\n    }"
    check("let decisions =" in code and code.count(end) == 1, "feedback sites")
    return code.replace(end, "\n        decisions." + str(int(key[1] == "H")) + "\n    }"), control


def plain(folder, key):
    return build(folder / key, *actor_source(key))


def corners(cell, prior, order):
    check(prior["inputs"] == cell["inputs"], "input")
    for world in ["fixed", "reversing"]:
        a, b = cell[world], prior[world]
        for k, old in [("LLL", "2/101"), ("HHH", "10/101")]:
            j = order.index(old)
            check(a["arm"][k] == b["arm"][old] and a["base"] == b["base"], "control")
            for row, ref in zip(a["paired"], b["paired"], strict=True):
                check(row[:3] == ref[:3] and row[3 + MODES.index(k)] == ref[j], "corner")


def verify(har, report, workers):
    check(1 <= workers <= 8, "workers")
    record = json.loads(report.read_bytes())
    parent = json.loads(GRID.read_bytes())["now"]
    check(parent["har"] == digest(har), "HAR")
    data = read(har)[0]
    cells = {}
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for key in MODES:
            plain(root, key)
        jobs = [(root, k, data) for k in BASES + FRESH]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name, item in pool.map(partial(audit_batch, keys=MODES), jobs):
                check(item == record["cells"][name], "wrong order " + name)
                if int(name) in BASES:
                    corners(item, parent["cells"][name], parent["order"])
                cells[name] = item
                print(name, flush=True)
    check(len({z for cell in cells.values() for z in cell["inputs"]}) == 2720, "input reuse")
    check(
        record
        == dict(
            schema="tfcd.roles-immediate.v1",
            protocol=digest(PROTOCOL),
            parent=digest(GRID),
            har=digest(har),
            fields=FIELDS,
            order=BASIS + MODES,
            cells=cells,
        ),
        "summary",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.har, args.report, args.workers)
    print("Verified 2,720 orders, 43,520 sealed paths and two controls across 104 earlier orders.")
