"""Reissue the earlier clean two-step schedule and a late-change negative control."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fault_eval import demand, save
from shifted_delay_eval import BYTES, COUNT, HEADER, flips, mask, matches, positions
from ticket_cap_eval import PARENT, PLAN, PROGRAM_SHA, build, verify_source

from tfcd.artifacts import digest, fixture


def run_one(exe, task, change, mode):
    p, i = divmod(task, 20)
    models, x, y = fixture()
    other = (i + 10) % 20
    labels = (np.argmax(x[i, :, :2], axis=1) ^ change).astype("<u8")
    body = b"".join(
        f.tobytes() for f in (models[i], x[i], labels, x[other], y[other], mask("delayed", p, i))
    )
    raw = subprocess.check_output([exe, "-1", str(mode)], input=body)
    demand(len(raw) == BYTES, "one clean run")
    return raw


def baseline(exe, task, switch, packed):
    seen = np.zeros(COUNT, bool)
    buf = bytearray()
    n = 0
    while not seen.all():
        k = int(seen.argmin())
        raw = run_one(exe, task, switch[k], 2)
        select = matches(raw, k, packed)
        demand(select[k] and not seen[select].any(), "price coverage")
        seen[select] = True
        payment = sum(a.bit_count() for a in raw[85:170])
        buf.extend(HEADER.pack(task, k, payment, int(select.sum())))
        buf.extend(raw)
        n += 1
    fifth = switch[288].copy()
    fifth[640:] ^= 1
    for mode in (0, 1):
        buf.extend(run_one(exe, task, fifth, mode))
    return n, bytes(buf)


def generate(out, workers):
    verify_source()
    demand(1 <= workers <= 8, "worker count")
    out.mkdir()
    archive = out / "prices.gz"
    meta = []
    switch = flips(positions())
    packed = np.packbits(switch, axis=1, bitorder="little")
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=4) as stream,
    ):
        exe = build(Path(tmp))
        jobs = [pool.submit(baseline, exe, task, switch, packed) for task in range(80)]
        for task, job in enumerate(jobs):
            count, raw = job.result()
            meta.append([count, hashlib.sha256(raw).hexdigest()])
            stream.write(raw)
            if task % 20 == 19:
                print(task + 1, sum(n for n, _ in meta), flush=True)
    save(
        out / "prices.json",
        dict(
            schema="tfcd.ticket-cap-reference.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=PROGRAM_SHA,
            archive=digest(archive),
            families=meta,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
