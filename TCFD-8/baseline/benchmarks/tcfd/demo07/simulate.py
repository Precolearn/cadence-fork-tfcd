"""Independent frozen streams. Simulated minutes, raw per-policy cost and verified outcomes."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.tcfd import meter, panel07, reversal, tracker07

cd = reversal.cd
SEEDS = (21, 32, *panel07.SEEDS)
KIND = "tcfd07-drift"
N = max(tracker07.drift.HORIZONS)
POLICIES = tuple(f"{a}_{v}" for a in tracker07.ARMS for v in tracker07.VIEWS)


def sources():
    files = panel07.sources()
    for module in ("drift", "tracker", "tracker05", "tracker07"):
        rel = f"benchmarks/tcfd/{module}.py"
        files.append((rel, reversal.life.ROOT / rel))
    return files + [("simulate.py", Path(__file__))]


def log(directory, seed):
    return directory / f"sim-{seed}.jsonl"


def schedule(seed):
    n = SEEDS.index(seed) % len(POLICIES)
    return POLICIES[n:] + POLICIES[:n]


def simulate(job):
    root, seed, require = job
    policies = tracker07.acquire(seed)
    events = list(tracker07.drift.events(seed))
    rows = [
        dict(minute=i, origin=o, token=t, choices={}, frames={}, reads={}, previews={})
        for i, (o, t) in enumerate(events, 1)
    ]
    costs = []
    for key in schedule(seed):
        policy = policies[key]
        start = meter.sample()
        t0 = time.process_time_ns()
        answers = [
            (policy.step(origin, token), policy.frames, policy.reads, policy.last_preview)
            for origin, token in events
        ]
        cpu_ns = time.process_time_ns() - t0
        stop = meter.sample()
        if require and meter.interval(start, stop) is None:
            raise RuntimeError("missing energy interval")
        for row, (a, f, count, preview) in zip(rows, answers, strict=True):
            row["choices"][key] = a
            row["frames"][key] = f
            row["reads"][key] = count
            row["previews"][key] = preview
        costs.append(
            dict(
                seed=seed,
                key=key,
                start=start,
                stop=stop,
                cpu_ns=cpu_ns,
                rank=getattr(policy, "rank", None),
                private_sweeps=policy.private_sweeps,
                previews=policy.previews,
            )
        )
    header = dict(
        format=tracker07.FORMAT,
        clock="simulated",
        seed=seed,
        training_episodes=tracker07.TRAINING_EPISODES,
    )
    with log(root, seed).open("x") as stream:
        for row in (header, *rows):
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    return costs


def aggregate(directory, readings, jobs):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("invalid worker count")
    schedule_all = [(s, k) for s in SEEDS for k in schedule(s)]
    if [(r["seed"], r["key"]) for r in readings] != schedule_all:
        raise ValueError("missing or disordered policy")
    if any(type(r["cpu_ns"]) is not int or r["cpu_ns"] <= 0 for r in readings):
        raise ValueError("invalid CPU duration")
    results = {}
    hashes = {}
    for seed in SEEDS:
        file = log(directory, seed)
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        rep = tracker07.status(file)
        if rep["seed"] != seed or not rep["simulated_complete"]:
            raise ValueError("incomplete simulated run")
        results[seed] = rep["metrics"]

    def group(seeds):
        out = tracker07.panel([log(directory, s) for s in seeds])
        if out["seeds"] != list(seeds):
            raise ValueError("seed mismatch")
        costs = {}
        for key in POLICIES:
            records = [r for r in readings if r["seed"] in seeds and r["key"] == key]
            samples = [
                (r["start"], r["stop"], N - results[r["seed"]][key][-1]["violations"])
                for r in records
            ]
            for r in records:
                if r["previews"] != results[r["seed"]][key][-1]["preview_count"] or (
                    (r["private_sweeps"] > 0)
                    != (key.endswith("_auto") and not key.startswith("lm_"))
                ):
                    raise ValueError("incorrect preview ledger")
            ns = sum(r["cpu_ns"] for r in records)
            physical = meter.pool(samples)
            if jobs != 1:
                # CPU package counters include simultaneous workers.
                physical.update(package_joules=None, joules_per_success=None)
            count = physical["successes"]
            costs[key] = dict(
                cpu_ns=ns,
                private_sweeps=sum(r["private_sweeps"] for r in records),
                cpu_ms_per_success=ns / (1e6 * count) if count else None,
                **physical,
            )
        out["costs"] = costs
        return out

    return dict(hashes=hashes, seed21=group([21]), seed32=group([32]), heldout=group(panel07.SEEDS))


def verify(directory, require=False):
    def check(body):
        if (
            body["seeds"] != list(SEEDS)
            or body["clock"] != "simulated"
            or body["training_episodes"] != tracker07.TRAINING_EPISODES
            or body["measures"] != aggregate(directory, body["readings"], body["jobs"])
        ):
            return "simulated outputs mismatch"
        if require and (
            body["jobs"] != 1
            or meter.pool([(r["start"], r["stop"], 0) for r in body["readings"]])["package_joules"]
            is None
        ):
            return "incomplete power meter"
        return None

    file = directory / "simulation.json"
    ok, msg = cd.Receipt.verify(file, sources=sources(), check=check)
    if not ok or cd.Receipt.read(file).kind != KIND:
        raise ValueError(msg)
    print(msg)


def run(directory, jobs, require):
    if require:
        start = meter.sample()
        time.sleep(0.25)
        if jobs != 1 or meter.interval(start, meter.sample()) is None:
            raise RuntimeError("requires one worker and advancing Linux package counters")
    directory.mkdir(exist_ok=False)
    initial = cd.Receipt.build(KIND, {}, sources()).source
    costs = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for records in workers.map(simulate, [(directory, s, require) for s in SEEDS]):
            costs.extend(records)
            print("seed", records[0]["seed"], "complete", flush=True)
    body = dict(
        clock="simulated",
        training_episodes=tracker07.TRAINING_EPISODES,
        seeds=SEEDS,
        jobs=jobs,
        readings=costs,
        measures=aggregate(directory, costs, jobs),
        execution=reversal.life.provenance.environment(),
    )
    receipt = cd.Receipt.build(KIND, body, sources())
    if receipt.source != initial:
        raise RuntimeError("benchmark sources changed")
    receipt.write(directory / "simulation.json")
    verify(directory, require)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--require-energy", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.verify, args.require_energy)
    else:
        run(args.out, args.jobs, args.require_energy)
