"""Rotate all four cuts through one block and compare two unchanged native layouts."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fault_eval import demand
from single_fault_eval import ROOT, compile_replay

from tfcd.artifacts import digest, fixture

PROTOCOL = "8d22abbd8aee0c2404debb6cb2f2ee8a51540b7eb71ce002074cfe47bbf21c46"
PARENT = "094012b9c81ae97eac19a27d48d8f0ad5ed0ef571fee423a4a562d71c5bae1ae"
CAPACITY = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
LAYOUTS = ("native", "dual64")


def sources():
    evidence = ROOT / "research/evidence"
    demand(digest(ROOT / "research/ROTATION_PROTOCOL.md") == PROTOCOL, "proof plan")
    demand(digest(evidence / "silence.json") == PARENT, "preceding study")
    demand(digest(evidence / "capacity.json") == CAPACITY, "layout record")
    return json.loads((evidence / "capacity.json").read_bytes())["source"]


def clock(row, shift):
    cuts = np.asarray([160, 300, 420, 560])
    adjusted = cuts // 8 * 8 + (cuts + shift) % 8
    index = np.arange(85)
    when = 8 * index + np.where(index % 2, row % 8, row // 8)
    asserted = np.zeros(680, "u1")
    asserted[when] = 1
    demand(np.all(when[2:] - when[:-2] == 16), "cadence")
    return adjusted, asserted


def produce(folder, layout, workers):
    actual = sources()[layout]
    folder.mkdir(exist_ok=False)
    exe = compile_replay(folder, layout)
    for key in ("control", "actor"):
        demand(digest(folder / layout / "src" / (key + ".rs")) == actual[key], "module")
    models, x, y = fixture()
    base = np.argmax(x[:, :, :2], axis=2)

    def trial(job):
        row, shift, i = job
        cuts, plan = clock(row, shift)
        label = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
        if not shift:
            demand(np.array_equal(label, y[i]), "original labels")
        other = (i + 10) % 20
        payload = models[i].tobytes() + x[i].tobytes() + label.astype("<u8").tobytes()
        payload += x[other].tobytes() + y[other].tobytes() + plan.tobytes()
        result = subprocess.check_output([exe, "instant"], input=payload)
        n = sum(b.bit_count() for b in result[85:170])
        demand(n >= 85 and len(result) == 255 * (n + 1), "truncated")
        return result

    stamp = hashlib.sha256()
    count = 0
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "branches.bin.gz").open("xb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=6) as tape,
    ):
        for row in range(64):
            for shift in range(8):
                for blob in pool.map(trial, [(row, shift, i) for i in range(20)]):
                    count += len(blob) // 255
                    stamp.update(blob)
                    tape.write(blob)
            print(layout, row, count, stamp.copy().hexdigest(), flush=True)
    print(layout, "verified", count, count * 680, stamp.hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("layout", choices=LAYOUTS)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    produce(args.directory.resolve(), args.layout, args.workers)
