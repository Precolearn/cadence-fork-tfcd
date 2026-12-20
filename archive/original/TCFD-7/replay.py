"""Replay interleaved streams and verify events, actions, previews, reads and frame counts."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import simulate

from benchmarks.tcfd import tracker07

ROOT = Path(__file__).resolve().parent


def canonical_log(file):
    digest = hashlib.sha256()
    for line in file.read_text().splitlines():
        digest.update((json.dumps(json.loads(line), sort_keys=True) + "\n").encode())
    return digest.hexdigest()


def repeat(seed):
    with tempfile.TemporaryDirectory() as transient:
        trial = Path(transient) / "trial.jsonl"
        tracker07.record(trial, seed=seed, simulate=True)
        digest = canonical_log(trial)
        if digest != canonical_log(simulate.log(ROOT / "simulation", seed)):
            raise ValueError(f"interleaved replay mismatch for seed {seed}")
        return dict(
            seed=seed, sha256=digest, events=simulate.N, choices=simulate.N * len(simulate.POLICIES)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    simulate.verify(ROOT / "simulation")
    logs = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for item in pool.map(repeat, simulate.SEEDS):
            logs.append(item)
            print(item["seed"], "matched", flush=True)
    summary = dict(
        comparison="Per-policy timing run vs interleaved tracker. Sorted JSON keys.",
        events=sum(r["events"] for r in logs),
        choices=sum(r["choices"] for r in logs),
        logs=logs,
    )
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
