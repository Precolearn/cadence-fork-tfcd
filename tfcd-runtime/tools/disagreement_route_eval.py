"""Generate independent shadow proposals for controls with complete one-step responses."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cut_elimination_eval import draws
from cut_followup_eval import BATCHES, variant
from cut_stress_eval import SEEDS
from entry_swap_eval import FOLLOW, PRIOR, STRESS
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from negative_table_eval import build_driver

from tfcd.artifacts import digest

PLAN = "bf03f2cf404eb867961dca42a8313337ab17e1f195fd0e94ca62cd42b76c8091"
CODE = "e59cb3ac0a83765a46c3c78e043e28276c707150c4937f7e4424c0e0a8005b08"
SOURCE = ROOT / "tools/disagreement_route.c"
FRESH = tuple(2027150101 + 100 * i for i in range(256))
ALL = (*BATCHES, *SEEDS, *FRESH)
KEY = "gap7-0"
WIDTH = 40 * 5 * 85


def validate(har):
    demand(
        digest(ROOT / "research/DISAGREEMENT_ROUTE_PROTOCOL.md") == PLAN and digest(SOURCE) == CODE,
        "design",
    )
    stress = PRIOR.with_name("cut-stress.json")
    demand(digest(PRIOR) == FOLLOW and digest(stress) == STRESS, "parents")
    previous = json.loads(PRIOR.read_bytes())
    old = json.loads(stress.read_bytes())
    points = previous["tape"]["points"]
    demand(
        points[KEY][3] == old["midpoint"] == 3.701494426280242 and digest(har) == old["tape"]["har"],
        "choice",
    )
    demand(len(set(ALL)) == len(ALL) == 1032, "orders")
    return points


def group(job):
    exe, source, seed = job
    rows = list(draws(source, seed))
    raw = subprocess.check_output([exe], input=b"".join(v for v, _, _ in rows))
    demand(len(raw) == WIDTH, "actions")
    check = np.unpackbits(np.frombuffer(raw, "u1").reshape(40, 5, 85)[:, 4], axis=1, bitorder="little")
    demand(np.array_equal(check, np.stack([y for _, y, _ in rows])), "pairing")
    return raw, [x for _, _, x in rows[::2]]


def run(har, out, workers):
    generate(har, out, workers, ALL, "tfcd.disagreement-route-inputs.v1", PLAN)


def generate(har, out, workers, seeds, schema, protocol):
    demand(1 <= workers <= 8, "workers")
    points = validate(har)
    out.mkdir()
    path = out / "proposals.gz"
    data = train_data(har)[0][:2]
    seen = set()
    order = hashlib.sha256()
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        path.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=4) as g,
    ):
        a, c, _ = variant(KEY, points=points)
        exe = build_driver(Path(tmp), SOURCE, a, c)
        jobs = [(exe, data, seed) for seed in seeds]
        for j, (raw, items) in enumerate(pool.map(group, jobs), 1):
            seen.update(items)
            demand(len(seen) == j * 20, "reused order")
            order.update("".join(items).encode())
            trace.update(raw)
            g.write(raw)
            if j % 32 == 0 or j == len(jobs):
                print(j, seeds[j - 1], flush=True)
    save(
        out / "groups.json",
        dict(
            schema=schema,
            protocol=protocol,
            driver=CODE,
            follow=FOLLOW,
            stress=STRESS,
            har=digest(har),
            key=KEY,
            starts=list(seeds),
            orders=order.hexdigest(),
            archive=digest(path),
            trace=trace.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
