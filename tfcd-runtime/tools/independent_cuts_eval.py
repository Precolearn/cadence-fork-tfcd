"""Exhaust four independently placed cuts, replaying all potentially uncorrected first votes."""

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

DESIGN = "7b4bbdf02bb3b244276fd365f9784b80bd62ae822c5e8cd0190739d767dcb83a"
PHASES = (0, 3, 7)
BASE = ROOT / "research"
COUNT = 4096
BLOCK = 32


def positions():
    base = np.array([160, 296, 416, 560])
    return base + np.array(np.unravel_index(np.arange(COUNT), (8, 8, 8, 8))).T


def flips(times):
    mask = np.zeros((len(times), 680), dtype="u1")
    for col in range(4):
        mask ^= np.arange(680) >= times[:, col : col + 1]
    return mask


def package(model, x, y, hold, expected, phase):
    plan = (np.arange(680) % 8 == phase).astype("u1")
    return b"".join(
        (
            model.tobytes(),
            x.tobytes(),
            y[0].tobytes(),
            hold.tobytes(),
            expected.tobytes(),
            plan.tobytes(),
            y[1:].tobytes(),
        )
    )


def generate(folder, workers):
    demand(digest(BASE / "INDEPENDENT_CUTS_PROTOCOL.md") == DESIGN, "design")
    demand(1 <= workers <= 8, "workers")
    prior = json.loads((BASE / "evidence/capacity.json").read_bytes())
    models, x, y = fixture()
    mask = flips(positions())
    base = np.argmax(x[:, :, :2], axis=2).astype("u1")
    demand(np.array_equal(base ^ mask[288], y), "reference cuts")
    folder.mkdir(parents=True, exist_ok=False)
    for layout in ("native", "dual64"):
        runner = compile_replay(folder, layout)
        for src in ("actor", "control"):
            demand(
                digest(folder / layout / "src" / (src + ".rs")) == prior["source"][layout][src],
                "wrong build",
            )

        def simulate(job, runner=runner):
            i, phase, at = job
            other = (i + 10) % 20
            labels = (base[i] ^ mask[at : at + BLOCK]).astype("<u8")
            payload = package(models[i], x[i], labels, x[other], y[other], phase)
            blob = subprocess.check_output([runner, "exposed"], input=payload)
            demand(len(blob) >= BLOCK * 255 and len(blob) % 255 == 0, "truncated")
            return blob

        stream_hash = hashlib.sha256()
        total = 0
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            (folder / (layout + ".bin.gz")).open("xb") as f,
            gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=6) as output,
        ):
            for phase in PHASES:
                for i in range(20):
                    start = total
                    jobs = [(i, phase, k) for k in range(0, COUNT, BLOCK)]
                    for data in pool.map(simulate, jobs):
                        total += len(data) // 255
                        stream_hash.update(data)
                        output.write(data)
                    print(layout, phase, 200 + i, total - start, total, flush=True)
        print(layout, "complete", total, stream_hash.hexdigest(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    generate(args.out, args.workers)
