"""Paired TCFD 07 reversal panel. Keep diagnostics and confirmation separate."""

import argparse
import time
from pathlib import Path

import torch

from benchmarks.tcfd import audit05, duel, meter, panel05, panel06, reversal, selective

cd = panel05.cd
life = panel05.life
ARMS = ("raw", "selective", "guarded", "adaptive", "consolidated", "lm")
SEEDS = tuple(range(57, 69))
GROUPS = {"diagnostic": (21, 32), "confirmation": SEEDS}
KIND = "tcfd-panel07-v1"
GUARD_WORK = panel05.GUARD_WORK
WARMUP = panel05.WARMUP


def sources():
    return panel06.sources() + [
        (f"benchmarks/tcfd/{name}.py", Path(__file__).with_name(f"{name}.py"))
        for name in ("consolidated", "panel07", "goal07")
    ]


def group(seeds):
    if seeds and all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds):
        for name, allowed in GROUPS.items():
            if set(seeds).issubset(allowed):
                return name
    raise ValueError("use distinct seeds within a single diagnostic or confirmation group")


def order(seeds):
    group(seeds)
    for i, seed in enumerate(seeds):
        shift = i % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            yield seed, arm


def trial(arm, seed, *, require_energy=False):
    if arm != "consolidated":
        return panel06.trial(arm, seed, require_energy=require_energy)

    from benchmarks.tcfd import consolidated

    agent = consolidated.Consolidated(seed)
    episodes = []
    for i, (phase, batch) in enumerate(duel.stream(seed, False), 1):
        start = meter.sample()
        t0 = time.process_time_ns()
        result = agent.cycle(batch)
        cpu_ns = time.process_time_ns() - t0
        stop = meter.sample()
        if require_energy and meter.interval(start, stop) is None:
            raise RuntimeError(f"invalid energy reading at {arm} {seed} cycle {i}")
        result.update(phase=phase, start=start, stop=stop, cpu_ns=cpu_ns, probe=agent.old_skill())
        if i in (3, 19):
            result["windows"] = reversal.windows(agent)
        episodes.append(result)
    return dict(arm=arm, seed=seed, episodes=episodes, final=life.topology(agent.brain))


def panel(runs, seeds, *, require_energy=False):
    """Reconstruct actions and costs in the actual six-way order, without retraining."""
    if [(r["seed"], r["arm"]) for r in runs] != list(order(seeds)):
        raise ValueError("incomplete or out-of-order panel")

    from benchmarks.tcfd import adaptive, consolidated

    legacy = [row for row in runs if row["arm"] in panel05.ARMS]
    audit05.audit(dict(runs=legacy, review_limit=selective.REVIEW_LIMIT))
    summary = {}
    for arm in ARMS:
        rows = [r for r in runs if r["arm"] == arm]
        schema = "guarded" if arm in ("adaptive", "consolidated") else arm
        for row in rows:
            for i, ep in enumerate(row["episodes"], 1):
                panel05._check_episode(schema, i, ep)
            if arm == "guarded":
                panel05._guard_work(row)
            elif arm == "adaptive":
                adaptive.audit(row)
            elif arm == "consolidated":
                consolidated.audit(row)
        summary[arm] = reversal.summarize(rows)
        if arm == "consolidated":
            summary[arm]["delayed"] = consolidated.summarize(rows)
        for key in GUARD_WORK:
            summary[arm][key] = sum(ep["work"].get(key, 0) for r in rows for ep in r["episodes"])
    if require_energy:
        intervals = [(e["start"], e["stop"], 0) for r in runs for e in r["episodes"]]
        if meter.pool(intervals)["package_joules"] is None or any(
            s["joules_per_success"] is None for s in summary.values()
        ):
            raise ValueError("incomplete energy panel")
    return summary


def verify(path, seeds=None, *, require_energy=False):
    def check(body):
        try:
            if (
                body["group"] != group(body["seeds"])
                or body["warmup"] != WARMUP
                or body["gain"] != selective.GAIN
                or body["review_limit"] != selective.REVIEW_LIMIT
                or (seeds is not None and list(seeds) != body["seeds"])
            ):
                return "protocol mismatch"
            expected = panel(body["runs"], body["seeds"], require_energy=require_energy)
            if cd.canonical_json(body["summary"]) != cd.canonical_json(expected):
                return "recorded metrics do not match actions and meter readings"
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            return f"invalid panel: {exc}"
        return None

    ok, message = cd.Receipt.verify(path, sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    if cd.Receipt.read(path).kind != KIND:
        raise ValueError("wrong receipt kind")
    print(message)


def run(path, seeds=SEEDS, *, require_energy=False):
    schedule = list(order(seeds))
    if path.exists():
        raise ValueError("need a fresh output path")
    if require_energy:
        start = meter.sample()
        time.sleep(0.25)
        if meter.interval(start, meter.sample()) is None:
            raise RuntimeError("no advancing Linux RAPL CPU package readings")
    torch.set_num_threads(1)
    files = sources()
    initial = cd.Receipt.build(KIND, {}, files).source
    for arm in ARMS:
        trial(arm, WARMUP)
    runs = []
    for seed, arm in schedule:
        row = trial(arm, seed, require_energy=require_energy)
        runs.append(row)
        print(seed, arm, reversal.score(row)["switches"], flush=True)
    # Audit exactly the serialized readings, including native bools and integer counts.
    runs = cd.Receipt.build(KIND, dict(runs=runs)).body["runs"]
    body = dict(
        execution=life.provenance.environment(),
        seeds=seeds,
        group=group(seeds),
        warmup=WARMUP,
        runs=runs,
        gain=selective.GAIN,
        review_limit=selective.REVIEW_LIMIT,
        summary=panel(runs, seeds, require_energy=require_energy),
    )
    receipt = cd.Receipt.build(KIND, body, files)
    if receipt.source != initial:
        raise RuntimeError("benchmark changed during execution")
    receipt.write(path)
    verify(path, seeds, require_energy=require_energy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--require-energy", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify, args.seeds, require_energy=args.require_energy)
    else:
        run(args.out, args.seeds or SEEDS, require_energy=args.require_energy)
