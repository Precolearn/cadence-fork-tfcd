"""Generate a separate drift panel, and bind validated event logs to their sources."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.tcfd import reversal, tracker

ROOT = Path(__file__).resolve().parent
cd = reversal.cd


def inputs():
    paths = reversal.sources()
    for name in ("drift", "tracker"):
        name = "benchmarks/tcfd/" + name + ".py"
        paths.append((name, reversal.life.ROOT / name))
    return paths + [("simulate.py", Path(__file__))]


def log(directory, seed):
    return directory / f"sim-{seed}.jsonl"


def simulate(file_and_seed):
    file, seed = file_and_seed
    tracker.record(file, seed=seed, simulate=True)
    return seed


def aggregate(directory):
    reports = []
    hashes = {}
    for seed in reversal.SEEDS:
        file = log(directory, seed)
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        result = tracker.status(file)
        if not (
            result["clock"] == "simulated"
            and result["seed"] == seed
            and result["simulated_complete"]
        ):
            raise ValueError(f"incomplete simulation for {seed}")
        reports.append(result)
    summary = {}
    for name in reports[0]["metrics"]:
        summary[name] = []
        for index, minute in enumerate(tracker.drift.HORIZONS):
            rows = [z["metrics"][name][index] for z in reports]
            totals = {
                k: sum(z[k] for z in rows)
                for k in ("violations", "losses", "at_risk", "missed", "directives", "frames")
            }
            n = minute * len(rows)
            risk = totals["at_risk"]
            summary[name].append(
                dict(
                    minutes=minute,
                    decisions=n,
                    **totals,
                    violation_rate=totals["violations"] / n,
                    drift_rate=totals["losses"] / risk if risk else None,
                )
            )
    return dict(hashes=hashes, pooled=summary)


def verify(directory):
    def check(body):
        if body["measures"] != aggregate(directory):
            return "log summaries differ"
        return None

    ok, msg = cd.Receipt.verify(directory / "simulation.json", sources=inputs(), check=check)
    if not ok:
        raise ValueError(msg)
    print(msg)


def run(directory, jobs):
    directory.mkdir(exist_ok=False)
    initial = cd.Receipt.build("tcfd04_drift", {}, inputs()).source
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for seed in workers.map(simulate, [(log(directory, s), s) for s in reversal.SEEDS]):
            print(f"seed {seed} complete", flush=True)
    body = dict(
        clock="simulated",
        training_episodes=tracker.TRAINING_EPISODES,
        seeds=reversal.SEEDS,
        measures=aggregate(directory),
        execution=reversal.life.provenance.environment(),
    )
    receipt = cd.Receipt.build("tcfd04_drift", body, inputs())
    if receipt.source != initial:
        raise ValueError("sources changed during drift run")
    receipt.write(directory / "simulation.json")
    verify(directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--out", type=Path)
    m.add_argument("--verify", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        run(args.out, args.jobs)
