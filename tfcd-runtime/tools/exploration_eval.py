"""Independent, freshly keyed trials. One false positive = any CONFIRMED in an interval."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tfcd.intervention import Interventions, Tier


def shift(pos, k, size=4):
    row, col = divmod(pos, size)
    di, dj = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)][k]
    return (row + di) % size * size + (col + dj) % size


def trial(job):
    mode, i = job
    seed = 200 + i
    rng = np.random.default_rng([seed, 371])
    code = rng.uniform(0.03, 0.97, size=(32, 24))
    pos = i % 16
    controller = Interventions(seed, null_windows=True)
    movie = Interventions(seed, null_windows=True, randomize=False) if mode == "movie" else None
    steps = 1536 if mode == "control" else 768
    noise = rng.integers(0, 4, size=steps)
    delay = i % 16 + 1
    history = [4] * delay
    blanks = 0
    hits = [False, False]
    micro = 0
    consecutive = 0
    peak = 0
    quota = [0] * 96
    sample = code[pos]
    revoked = False
    for t in range(steps):
        req = controller.observe(sample)
        key = req.simulation_key
        if req.tier == Tier.CONFIRMED:
            if not req.evidence or not req.progress > 0:
                raise RuntimeError("unauthorized")
            if t < 768:
                hits[0] = True
            elif revoked:
                hits[1] = True
        if t >= 768 and not req.evidence:
            revoked = True
        blanks += int(key == 4)
        consecutive -= quota[t % 96]
        quota[t % 96] = int(req.tier == Tier.MICRO)
        consecutive += quota[t % 96]
        micro += quota[t % 96]
        peak = max(peak, consecutive)
        if peak > 2:
            raise RuntimeError("quota overrun")
        if mode == "movie":
            pos = shift(pos, movie.observe(sample).simulation_key)
            sample = code[pos]
        elif mode == "echo":
            history.append(key)
            sample = code[history.pop(0)]
        elif mode == "partial":
            sample = code[int(noise[t]) + 8].copy()
            sample[:5] = code[key, :5]
        elif mode == "third":
            pos = shift(pos, int(noise[t]))
            sample = code[pos]
        else:
            if t >= 768 and key < 4:
                key = (key + 2) % 4
            pos = shift(pos, key)
            sample = code[pos]
    return (int(hits[0]), int(hits[1]), peak, blanks, micro)


def evaluate(count=768, workers=4):
    summary = {
        "first_key": "fresh OS random nibble after independently drawn delay",
        "steps_per_interval": 768,
        "criterion": "any CONFIRMED, excluding MICRO",
        "modes": {},
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in ("control", "movie", "echo", "partial", "third"):
            trials = 20 if name == "control" else count
            rows = np.array(list(pool.map(trial, [(name, i) for i in range(trials)], chunksize=8)))
            item = dict(
                trials=trials,
                confirmed=int(rows[:, 0].sum()),
                peak_micro_96=int(rows[:, 2].max()),
                blank_steps=int(rows[:, 3].sum()),
                micro_steps=int(rows[:, 4].sum()),
            )
            if name == "control":
                item["confirmed_after_revocation"] = int(rows[:, 1].sum())
            if name == "echo":
                item["by_delay"] = [int(rows[k::16, 0].sum()) for k in range(16)]
            summary["modes"][name] = item
            print(name, item, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(evaluate(), f, indent=2, sort_keys=True)
        f.write("\n")
