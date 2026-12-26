"""Audit the paired margin grid with a rebuilt controller and full sealed state reads."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_bank_count import FIELDS, LEGACY, NEW, history, nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_live_proposal import comparators
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

BASIS = ["K48", "K96", "H"]
MODES = ["6/101", "2/101", "10/110", "6/110", "2/110", "10/101", "4/101", "8/101", "4/110", "8/110"]
HELD = list(range(2027050101, 2027053301, 100))


def parameters(key):
    check(key in MODES, "unknown arm")
    a, b = key.split("/")
    return {"2": "0.2", "4": "0.4", "6": "0.6", "8": "0.8", "10": "1.0"}[a], (
        "1.1" if b == "110" else "1.01"
    )


def plain(folder, key):
    threshold, speed = parameters(key)
    actor, control = sources("dual64")
    code = actor.replace("Hot<64>; 3", "Hot<96>; 2").replace("Hot::ZERO; 3", "Hot::ZERO; 2")
    code = (
        code.replace("self.count < 3", "self.count < 2")
        .replace("&mut self.context, 2", "&mut self.context, 1")
        .replace("&mut self.count, 3", "&mut self.count, 2")
    )
    code = code.replace(
        "let limit = if self.slow < 0.03 { 0.2 } else { 1.0 };",
        "let limit = if self.slow < 0.03 { 0.2 } else { " + threshold + " };",
    )
    return build(
        folder / key.replace("/", "_"), code.replace("self.fast >= 1.1", "self.fast >= " + speed), control
    )


def audit_batch(task, *, keys=MODES):
    folder, start, data = task
    streams = list(samples(data, start))
    libs = {k: native(folder / k.replace("/", "_") / "target/release/libtfcd_s1.so") for k in keys}
    outcomes = {}
    for w in ["fixed", "reversing"]:
        signed = hashlib.sha256()
        paired = []
        recs = {k: [] for k in keys}
        for m, (x, original, _) in zip(fixture()[0], streams, strict=True):
            y = original.copy()
            if w == "reversing":
                y ^= np.isin(np.arange(680), np.r_[160:300, 420:560])
            h, anchor = comparators(x, y)
            neighbors = [nearest(x, y, n) for n in [48, 96]]
            row = [int((a == y[60:]).sum()) for a in [*neighbors, h[60:]]]
            check(row[0] == anchor, "48")
            for k, lib in libs.items():
                observed = history(lib, "A2x96", m, x, y, h, neighbors[0], signed)
                recs[k].append(observed)
                row.append(observed[0])
            paired.append(row)
        base = dict(zip(BASIS, np.sum(np.asarray(paired)[:, :3], axis=0).tolist(), strict=True))
        arm = {k: list(map(sum, zip(*v, strict=True))) for k, v in recs.items()}
        outcomes[w] = dict(base=base, arm=arm, trace=signed.hexdigest(), paired=paired)
    return str(start), dict(**outcomes, inputs=[v[2] for v in streams])


def verify(har, report, workers):
    check(1 <= workers <= 8, "workers")
    base = ROOT / "research/evidence/bank-count.json"
    anchor = json.loads(base.read_bytes())
    data = read(har)[0]
    cells = {}
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        for k in MODES:
            plain(root, k)
        jobs = [(root, n, data) for n in [*LEGACY, *NEW, *HELD]]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for label, item in pool.map(audit_batch, jobs):
                if int(label) not in HELD:
                    known = anchor["cells"][label]
                    check(known["inputs"] == item["inputs"], "orders")
                    for w in ("fixed", "reversing"):
                        for k, prior in (("10/110", "A2x96"), ("2/101", "L2x96")):
                            check(item[w]["arm"][k] == known[w]["arm"][prior], "corners")
                cells[label] = item
                print(label, flush=True)
    check(len({v for cell in cells.values() for v in cell["inputs"]}) == 2080, "draw reuse")
    actual = json.loads(report.read_bytes())
    for k in cells:
        check(actual["cells"][k] == cells[k], "cell " + k)
    check(
        actual
        == dict(
            schema="tfcd.margin-immediate.v1",
            protocol=digest(ROOT / "research/MARGIN_GRID_PROTOCOL.md"),
            base=digest(base),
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
    opt = p.parse_args()
    verify(opt.har, opt.report, opt.workers)
    print("Verified 2,080 input orders, 41,600 sealed paths and the two prior corners.")
