"""Reissue every person-specific intersection at its last representable cut."""

import argparse
import gzip
import hashlib
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import check
from check_expiry import Host
from check_negative_split import NAMES
from check_negative_split_replay import actor, configure, last
from context_lock_build import build

from tfcd.artifacts import digest, fixture


def intersections(raw, spans):
    offset = 0
    for entry in spans:
        lo, hi = entry["span"]
        text, name = entry["name"].split("/")
        key = bytes((int(text), NAMES.index(name)))
        x = lo
        while x < hi:
            row = raw[offset : offset + 112]
            offset += 112
            check(len(row) == 112 and row[:2] == key, "order")
            a, b = struct.unpack("<dd", row[-24:-8])
            check(-32 <= a <= x < b <= 32 and (x == lo or a == x), "nonoverlap")
            yield row, last(x, min(hi, b))
            x = b
    check(offset == len(raw), "unnecessary path")


def reissue(job):
    lib, m, x, y, raw, spans = job
    core = configure(lib)
    count = 0
    for row, c in intersections(raw, spans):
        core.begin_trial(row[0], row[1], c)
        host = Host(core, m, x, y)
        prev = None
        for t in range(680):
            host.next(t, prev, "timely")
            prev = host.frame[11]
            check(prev == (row[2 + t // 8] >> (t % 8)) & 1, "issued")
        bounds = struct.pack("<QQII", *[core.ledger(i) for i in range(3, 7)])
        check(bounds == row[-24:] and core.ledger(7) == row[87], "decision record")
        count += 1
    return count


def verify(directory, har, report, workers):
    check(1 <= workers <= 8, "worker count")
    evidence = json.loads(report.read_bytes())
    meta = json.loads((directory / "groups.json").read_bytes())
    check(
        meta == evidence["tape"]
        and meta["har"] == digest(har)
        and meta["archive"] == digest(directory / "cuts.gz"),
        "archive",
    )
    models = fixture()[0]
    train = read(har)[0]
    count = 0
    signed = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        gzip.open(directory / "cuts.gz", "rb") as tape,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = build(Path(tmp) / "proof", *actor())
        for group, row in zip(meta["groups"], evidence["history"], strict=True):
            seed = group["seed"]
            check(len(group["sizes"]) == 40 and seed == row["seed"], "panels")
            jobs = []
            for i, (x, y, mark) in enumerate(samples(train, seed)):
                check(group["orders"][i] == mark, "draw")
                for w in (0, 1):
                    truth = y.copy()
                    if w:
                        truth[160:300] ^= 1
                        truth[420:560] ^= 1
                    n = group["sizes"][2 * i + w]
                    raw = tape.read(n * 112)
                    check(n > 0 and n * 112 == len(raw), "record width")
                    signed.update(raw)
                    jobs.append((lib, models[i], x, truth, raw, row["regions"]))
            counts = list(pool.map(reissue, jobs))
            check(counts == group["sizes"], "replayed")
            count += sum(counts)
            print(seed, count, flush=True)
        check(
            count == evidence["paths"] and signed.hexdigest() == meta["trace"] and not tape.read(1),
            "total",
        )
    print("Verified", count, "clipped last-point replays.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, opt.har, opt.report, opt.workers)
