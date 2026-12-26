"""Rebuild both sides from subject IDs, redrawn windows, sorted neighbors and the uninstrumented ABI."""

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
from check_disagreement_replay import ORDERS
from check_expiry import Host
from check_followup_immediate import source
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

NEW = list(range(2027800101, 2027825701, 100)) + list(range(2027830101, 2027855701, 100))
ORIGINAL = ORDERS + list(range(2027190101, 2027241301, 100))
PLAN = ROOT / "research/SUPPORT_TABLE_PROTOCOL.md"
SEAL = "747425318b2f97f48018aacb08572876f0c5f6236402c23bdd9b3e9ee2fd1aac"


def schedule(tape, lib, data, hashes):
    for i, seed in enumerate(NEW):
        raw = tape.read(17000)
        check(len(raw) == 17000, "truncated pair")
        hashes.update(raw)
        yield seed, lib, data[i // 256], raw


def reproduce(job):
    seed, lib, data, raw = job
    code = native(lib)
    ledger = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(20, 2, 5, 680)
    models = fixture()[0]
    ids = []
    for i, (x, ref, ident) in enumerate(samples(data, seed)):
        ids.append(ident)
        changes = np.random.default_rng([seed + i, 9126])
        cuts = [int(changes.integers(lo, lo + 80)) for lo in [100, 240, 380, 520]]
        for world in range(2):
            y = ref.copy()
            if world:
                y ^= (np.searchsorted(cuts, np.arange(680), side="right") % 2).astype(y.dtype)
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


def verify(har, folder, choice, workers):
    check(1 <= workers <= 8 and digest(choice) == SEAL, "choice")
    check(len(set(NEW + ORIGINAL)) == 2056, "draw starts")
    data = read(har)
    ids = []
    archive = folder / "proposals.gz"
    stamp = hashlib.sha256()
    with (
        TemporaryDirectory() as d,
        gzip.open(archive, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build(Path(d) / "sealed", *source("gap7-0"))
        for j, group in enumerate(pool.map(reproduce, schedule(f, lib, data, stamp)), 1):
            ids.extend(group)
            if j % 32 == 0:
                print(j, flush=True)
        check(not f.read(1), "trailing pair")
    check(len(set(ids)) == 10240, "duplicate order")
    check(
        set(ids).isdisjoint(ident for start in ORIGINAL for _, _, ident in samples(data[0], start)),
        "reused training order",
    )
    check(
        json.loads((folder / "groups.json").read_bytes())
        == dict(
            schema="tfcd.support-table-inputs.v1",
            protocol=digest(PLAN),
            choice=SEAL,
            har=digest(har),
            driver=digest(ROOT / "tools/disagreement_route.c"),
            starts=NEW,
            orders=hashlib.sha256("".join(ids).encode()).hexdigest(),
            trace=stamp.hexdigest(),
            archive=digest(archive),
        ),
        "manifest",
    )
    print("Verified both sides, 10,240 new orders and 13,926,400 native steps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("har", "folder", "choice"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
