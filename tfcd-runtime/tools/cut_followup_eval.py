"""Lock one representative per surviving region before any new-order or shifted trial."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import make
from margin_grid_immediate import CONTROLS, FIELDS, series
from policy_check_eval import CASES
from policy_check_eval import variant as locked
from write_reasons_eval import ORDERS, TRIALS, request

from tfcd.artifacts import digest

PLAN = "ecc94c8e34aa31c1e6a3adf5cdabd0730650ab8219c8a078e2d254788fcc16b9"
DESIGN = ROOT / "research/CUT_FOLLOWUP_PROTOCOL.md"
BASE = ROOT / "research/evidence/cut-elimination.json"
PARENT = "7cd6e499e663dd04d5f035a14bc05b4805839a870586adbe865458c16b18fd77"
HELD = tuple(2027080101 + j * 100 for j in range(64))
BATCHES = (*ORDERS, *HELD)


def select(book):
    points = {}
    for rule, suffix in [(250, "5"), (254, "7")]:
        for mode, name in [("vote", "vote_low"), ("fast", "fast_high"), ("gap", "gap_low")]:
            code = f"{rule}/{name}"
            for i, (a, b) in enumerate(book["surviving"][code]):
                value = (a + b) / 2
                if value >= b:
                    value = a
                demand(-32 <= a <= value < b <= 32, "representative")
                points[f"{mode}{suffix}-{i}"] = [code, a, b, value]
    return points


def scope(workers, prior=BASE):
    demand(1 <= workers <= 8 and digest(DESIGN) == PLAN and digest(prior) == PARENT, "contract")
    points = select(json.loads(prior.read_bytes()))
    demand(len(points) > 0 and len(set(BATCHES)) == 264, "panel")
    return dict(protocol=PLAN, parent=PARENT, points=points)


def variant(name, *, points):
    key = name.split("-")[0]
    src, ctl, sensor = locked(key)
    return replace_one(src, str(CASES[key]), str(points[name][3])), ctl, sensor


def instant(out, har, workers, prior=BASE):
    meta = scope(workers, prior)
    keys = list(meta["points"])
    data = train_data(har)[0][:2]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in keys:
            make(root, name, False, variant=partial(variant, points=meta["points"]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cells = {}
            for seed, row in pool.map(partial(series, keys=keys), [(root, data, s) for s in BATCHES]):
                cells[seed] = row
                print(seed, flush=True)
    save(
        out,
        dict(
            schema="tfcd.followup-now.v1",
            **meta,
            har=digest(har),
            fields=list(FIELDS),
            order=[*CONTROLS, *keys],
            cells=cells,
        ),
    )


def delayed(out, workers, prior=BASE):
    meta = scope(workers, prior)
    keys = list(meta["points"])
    out.mkdir()
    path = out / "paths.gz"
    trace = hashlib.sha256()
    sizes = {}
    with (
        path.open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for name in keys:
            with TemporaryDirectory() as root:
                exe = make(Path(root), name, True, variant=partial(variant, points=meta["points"]))
                sizes[name] = []
                for n, raw in pool.map(partial(request, exe), TRIALS):
                    sizes[name].append(n)
                    trace.update(raw)
                    tape.write(raw)
                    if len(sizes[name]) in (1, 20, 40, 60, 80, 81):
                        print(name, len(sizes[name]), sum(sizes[name]), flush=True)
    save(
        out / "masks.json",
        dict(
            schema="tfcd.followup-late.v1",
            **meta,
            counts=sizes,
            trace=trace.hexdigest(),
            archive=digest(path),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--har", type=Path)
    args = p.parse_args()
    if args.har:
        instant(args.output, args.har, args.workers)
    else:
        delayed(args.output, args.workers)
