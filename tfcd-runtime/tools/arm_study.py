"""Deterministic diagnostic sweep. Separate from all OS-random confirmation trials."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor as Pool
from pathlib import Path

import numpy as np

from tfcd.intervention import LIBRARY, Interventions
from tfcd.worlds import Plant


def trial(args):
    mode, i, library = args
    seed = 200 + i
    ctrl = mode == "ctrl"
    if ctrl:
        pos = i % 16
        code = np.random.default_rng([seed, 371]).uniform(0.03, 0.97, size=(32, 24))
        gate = Interventions(seed, library=library, randomize=False, null_windows=True)
        n = 1536
    else:
        pos = (2, 2)
        plant = Plant("tanks", seed)
        gate = Interventions(seed, spent=1802, library=library, randomize=False, null_windows=True)
        n = 1800
    rows = np.zeros((n, 24), dtype=np.uint64)
    for t in range(n):
        sample = code[pos] if ctrl else plant.sense(pos)
        rows[t] = gate._step(sample)
        k = int(rows[t, 1])
        if ctrl:
            if t >= 768 and k < 4:
                k = (k + 2) % 4
            di, dj = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)][k]
            pos = ((pos // 4 + di) % 4) * 4 + (pos % 4 + dj) % 4
        else:
            pos = plant.transition(pos, k)

    # event counts before/after reversal
    def part(r):
        support = (r[:, 18] & r[:, 19]).astype(bool)
        live = r[:, 23].astype(bool)
        awake = r[:, 2] == 1
        positive = r[:, 10].copy().view("f8") > 0
        return [
            int(v)
            for v in (
                np.sum(r[:, 4] == 2),
                support.sum(),
                live.sum(),
                (live & awake).sum(),
                (live & positive).sum(),
                r[:, 17].sum(),
                support[-1],
                live[-1],
                np.argmax(live),
            )
        ]

    a = part(rows[:768])
    b = part(rows[768:])
    if (ctrl and (not a[0] or not b[0] or not b[5])) or (not ctrl and not b[-2]):
        return [seed, a, b]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=LIBRARY)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = dict(
        seeds=[200, 519],
        draws="offline deterministic",
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        fields="count_confirmed two_tests live live_awake live_progress resets two_tests_last live_last first_live",
    )
    with Pool(5) as pool:
        for mode in ("ctrl", "tanks"):
            rows = list(
                filter(bool, pool.map(trial, [(mode, i, args.library) for i in range(320)], chunksize=6))
            )
            report[mode] = dict(failed=len(rows), total=320, misses=rows)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write(chr(10))
    print(report["library_sha256"], report["ctrl"]["failed"], report["tanks"]["failed"])
