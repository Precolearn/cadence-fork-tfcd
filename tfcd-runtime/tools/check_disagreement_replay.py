"""Independently reissue both proposals and check the scored nearest-neighbor windows."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import nearest, samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_expiry import Host
from check_followup_immediate import SEEDS, source
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

ORDERS = SEEDS + list(range(2027090101, 2027141301, 100)) + list(range(2027150101, 2027175701, 100))
PLAN = ROOT / "research/DISAGREEMENT_ROUTE_PROTOCOL.md"
FOLLOW = ROOT / "research/evidence/cut-followup.json"
STRESS = FOLLOW.with_name("cut-stress.json")


def schedule(tape, lib, data, hashes, orders):
    for seed in orders:
        raw = tape.read(17000)
        check(len(raw) == 17000, "truncated pair")
        hashes.update(raw)
        yield seed, lib, data, raw


def reproduce(job):
    seed, lib, data, raw = job
    code = native(lib)
    ledger = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(20, 2, 5, 680)
    models = fixture()[0]
    ids = []
    for i, (x, ref, ident) in enumerate(samples(data, seed)):
        ids.append(ident)
        for world in range(2):
            y = ref.copy()
            if world:
                y[160:300] ^= 1
                y[420:560] ^= 1
            a, k, b, h, truth = ledger[i, world]
            check(np.array_equal(y, truth), "underlying outcome")
            for target, width in [(k, 48), (b, 96)]:
                check(
                    not target[:60].any() and np.array_equal(target[60:], nearest(x, y, width)), "nearest"
                )
            host = Host(code, models[i], x, y)
            last = None
            for t in range(680):
                host.next(t, last, "timely")
                last = host.frame[11]
                check(last == a[t] and host.frame[10] == h[t], "native stream")
    return ids


def verify(folder, har, workers):
    check(len(set(ORDERS)) == 1032, "draws")
    replay(folder, har, workers, ORDERS, PLAN, "tfcd.disagreement-route-inputs.v1")
    print("Verified 41,280 trajectories, 28,070,400 native steps and 20,640 distinct draws.")


def replay(folder, har, workers, seeds, plan, schema):
    check(1 <= workers <= 8, "workers")
    data = read(har)[0]
    metadata = json.loads((folder / "groups.json").read_bytes())
    archive = folder / "proposals.gz"
    content = hashlib.sha256()
    ids = []
    with (
        TemporaryDirectory() as d,
        gzip.open(archive, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build(Path(d) / "sealed", *source("gap7-0"))
        for j, group in enumerate(pool.map(reproduce, schedule(f, lib, data, content, seeds)), 1):
            ids.extend(group)
            if j % 32 == 0:
                print(j, flush=True)
        check(not f.read(1), "trailing proposal")
    check(len(set(ids)) == len(ids) == 20 * len(seeds), "draw collision")
    check(
        metadata
        == dict(
            schema=schema,
            protocol=digest(plan),
            driver=digest(ROOT / "tools/disagreement_route.c"),
            follow=digest(FOLLOW),
            stress=digest(STRESS),
            har=digest(har),
            key="gap7-0",
            starts=seeds,
            orders=hashlib.sha256("".join(ids).encode()).hexdigest(),
            archive=digest(archive),
            trace=content.hexdigest(),
        ),
        "provenance",
    )
    return ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
