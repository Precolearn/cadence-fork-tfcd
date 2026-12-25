"""Can we recognize the long silence left by one wrong first ballot? Offline controls only."""

import argparse
import gzip
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fault_eval import demand
from review_window_eval import CUTS, ROOT, compile_replay

from tfcd.artifacts import digest, fixture

PLAN = "530c483f89fe8cb85de0baf84f4368de260fe86149f51ec5c790ee72fb57e715"
FRESH = {"random": 16, "alternating": 64, "crowded": 4}


def challenge(name, r, i):
    cuts = np.asarray(CUTS) + np.random.default_rng([25122591, i]).integers(-20, 21, 4)
    index = np.arange(85)
    if name == "random":
        pos = np.random.default_rng([25122592, r, i]).integers(0, 8, 85)
    elif name == "alternating":
        pos = np.where(index % 2, r % 8, r // 8)
    else:
        demand(name == "crowded", "unknown schedule")
        pos = 7 * (((index + r) % 4) >= 2)
    sites = 8 * index + pos
    plan = np.zeros(680, dtype="u1")
    plan[sites] = 1
    span = sites[2:] - sites[:-2]
    demand(
        np.all((span >= 9) & (span <= 23)) and (name != "alternating" or np.all(span == 16)), "spacing"
    )
    return cuts, plan


def produce(folder, workers):
    demand(digest(ROOT / "research/SILENCE_PROTOCOL.md") == PLAN, "design")
    models, x, original = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    folder.mkdir(exist_ok=False)
    exe = compile_replay(folder, "native")

    def trial(job):
        group, r, i = job
        cuts, plan = challenge(group, r, i)
        label = base[i] ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
        other = (i + 10) % 20
        packet = models[i].tobytes() + x[i].tobytes() + label.astype("<u8").tobytes()
        packet += x[other].tobytes() + original[other].tobytes() + plan.tobytes()
        return subprocess.check_output([exe, "instant"], input=packet)

    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (folder / "branches.bin.gz").open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0, compresslevel=6) as archive,
    ):
        for name, n in FRESH.items():
            for r in range(n):
                for raw in pool.map(trial, [(name, r, i) for i in range(20)]):
                    archive.write(raw)
                print(name, r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    produce(args.folder.resolve(), args.workers)
