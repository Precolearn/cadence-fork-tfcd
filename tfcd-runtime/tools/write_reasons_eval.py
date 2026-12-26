"""Restrict only the three existing entry conditions in isolated controller copies."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import ROW, make, mask
from margin_grid_immediate import CONTROLS, FIELDS, series
from switch_confirm_eval import LABEL, STARTS, locked
from switch_outage_eval import PERSON, PHASE, shifted
from switch_range_eval import SEEDS

from tfcd.artifacts import digest, fixture

PLAN = "0a7dd09eccad56f94d01cbbfa35fde9819799ffa5a2826c2d3bc63b9934a2dcc"
PARENT = "01163832443a9fb30d95cf120e6f558ce7a5b3979d6a73dee804fd401626d100"
DESIGN = ROOT / "research/WRITE_REASONS_PROTOCOL.md"
BASE = ROOT / "research/evidence/switch-outage.json"
CHANGES = ("m7", "n4", *(f"m{i}" for i in range(7)), *(f"n{i}" for i in range(7) if i != 4))
ORDERS = (*SEEDS, *STARTS)
TRIALS = [(p, i, False) for p in range(4) for i in range(20)] + [(PHASE, PERSON, True)]
CLAUSES = (
    "write_conflict",
    "self.ans.mode == 1",
    "self.votes(self.context, &self.last_key, enabled)[a] < 0.2",
)


def variant(name):
    demand(name in CHANGES, "filter")
    source, control, sensor = locked(LABEL)
    # A sees the previous vote. C is evaluated after any change, but before insertion.
    mask_id = int(name[1])
    old = " || ".join(CLAUSES)
    choose = " || ".join(text for k, text in enumerate(CLAUSES) if mask_id & (1 << k)) or "false"
    test = f"if reward {{ {old} }} else {{ {choose} }}" if name.startswith("n") else choose
    if name[0] == "m" and not mask_id & 1:
        source = replace_one(source, "let write_conflict =", "let _write_conflict =")
    return (
        replace_one(source, "if " + old, "let insert = " + test + ";\n        if insert"),
        control,
        sensor,
    )


def scope(workers):
    demand(digest(DESIGN) == PLAN and digest(BASE) == PARENT and 1 <= workers <= 8, "scope")


def immediate(output, har, workers):
    scope(workers)
    data = train_data(har)[0][:2]
    cells = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key in CHANGES:
            make(root, key, False, variant=variant)
        jobs = [(root, data, s) for s in ORDERS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for seed, row in pool.map(partial(series, keys=CHANGES), jobs):
                cells[seed] = row
                print(seed, flush=True)
    save(
        output,
        dict(
            schema="tfcd.reasons-now.v1",
            protocol=PLAN,
            parent=PARENT,
            har=digest(har),
            fields=list(FIELDS),
            order=[*CONTROLS, *CHANGES],
            cells=cells,
        ),
    )


def request(exe, job):
    p, i, change = job
    models, x, y = fixture()
    h = (i + 10) % 20
    truth = shifted()[2][i] if change else y[i]
    inputs = (
        models[i].tobytes()
        + x[i].tobytes()
        + truth.tobytes()
        + x[h].tobytes()
        + y[h].tobytes()
        + mask("delayed", p, i).tobytes()
    )
    raw = subprocess.check_output([exe], input=inputs)
    n = sum(b.bit_count() for b in raw[85:170])
    demand(218 <= n <= 680 and len(raw) == ROW * (n + 1), "layout")
    return n, raw


def delayed(output, workers):
    scope(workers)
    output.mkdir()
    archive = output / "paths.gz"
    sizes = {}
    trace = hashlib.sha256()
    with (
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for key in CHANGES:
            with TemporaryDirectory() as tmp:
                exe = make(Path(tmp), key, True, variant=variant)
                sizes[key] = []
                for n, raw in pool.map(partial(request, exe), TRIALS):
                    sizes[key].append(n)
                    trace.update(raw)
                    tape.write(raw)
                    if len(sizes[key]) in (1, 20, 40, 60, 80, 81):
                        print(key, len(sizes[key]), sum(sizes[key]), flush=True)
    save(
        output / "masks.json",
        dict(
            schema="tfcd.reasons-late.v1",
            protocol=PLAN,
            parent=PARENT,
            counts=sizes,
            trace=trace.hexdigest(),
            archive=digest(archive),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--har", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.har:
        immediate(args.output, args.har, args.workers)
    else:
        delayed(args.output, args.workers)
