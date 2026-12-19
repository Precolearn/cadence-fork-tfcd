"""Matched online TCFD lives with a frozen old-skill test and per-episode energy ledger."""

import argparse
import copy
import itertools
import statistics
import time
from pathlib import Path

import torch

from benchmarks.tcfd import duel, meter, selective

life = duel.life
cd = life.cd
ARMS = ("raw", "readonly", "selective", "lm")
SEEDS = tuple(range(18, 30))
SWITCHES = (8, 12, 16)
KIND = "tcfd-reversal-v1"


def sources():
    return life.provenance.sources(
        life.ROOT,
        "benchmarks/competitors.py",
        *(
            f"benchmarks/tcfd/{name}.py"
            for name in ("life", "energy", "meter", "tiny_lm", "duel", "selective", "reversal")
        ),
    )


def participant(arm, seed):
    if arm in ("raw", "lm"):
        return duel.Participant(arm, seed)
    if arm not in ("readonly", "selective"):
        raise ValueError(arm)
    return selective.Selective(seed, repair=arm == "selective")


def windows(agent):
    """Probe the last choice in all sixteen length-four direct contexts, in isolation."""
    choices = []
    for context in itertools.product((0, 1), repeat=4):
        if agent.lm is not None:
            choice = agent.lm._choose(context)
        else:
            frozen = copy.deepcopy(agent.brain)
            for symbol in context:
                choice = int(frozen.act(life.ROWS[symbol], greedy=True)[0])
        choices.append(choice)
    return choices


def recovery(correct, *, sustained=False):
    """First completion of one (or two disjoint consecutive) 14/16 windows."""
    width = 32 if sustained else 16
    for t in range(width, len(correct) + 1):
        if sum(correct[t - 16 : t]) >= 14 and (
            not sustained or sum(correct[t - 32 : t - 16]) >= 14
        ):
            return t
    return None


def retention(acquired, final):
    if len(acquired) != len(final) or any(a not in (0, 1) for a in acquired + final):
        raise ValueError("invalid probe choices")
    mastered = [i for i, a in enumerate(acquired) if a == i % 2]
    return dict(
        learned=len(mastered),
        retained=sum(final[i] == i % 2 for i in mastered),
        final_hits=sum(x == i % 2 for i, x in enumerate(final)),
        total=len(final),
    )


def score(row):
    """Reconstruct rewards and switch positions after the agent finished."""
    series = []
    episodes = row["episodes"]
    for ep, (phase, batch) in zip(episodes, duel.stream(row["seed"], False), strict=True):
        work = ep["work"]
        count = len(batch) + int(phase != "direct")
        if (
            phase != ep["phase"]
            or work["outcomes"] != count
            or work["executions"] != count
            or work["proposals"] != count + 1
            or not set(ep["actions"]) <= {"0", "1"}
        ):
            raise ValueError("unexpected phase or unbalanced outcome ledger")
        hits = [int(a) == t[2] for a, t in zip(ep["actions"], batch, strict=True)]
        if work.get("losses", 0) != len(batch) - sum(hits):
            raise ValueError("inconsistent rewards")
        series.append(hits)
    switches = []
    for i in SWITCHES:
        block = sum(series[i - 1 : i + 3], [])
        switches.append(
            dict(
                episode=i,
                first24=sum(block[:24]),
                recovery=recovery(block),
                sustained=recovery(block, sustained=True),
            )
        )
    return dict(
        hits=[sum(s) for s in series],
        switches=switches,
        old=retention(episodes[2]["probe"]["choices"], episodes[-1]["probe"]["choices"]),
        context=retention(episodes[2]["windows"], episodes[-1]["windows"]),
    )


def trial(arm, seed, *, require_energy=False):
    agent = participant(arm, seed)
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
            result["windows"] = windows(agent)
        episodes.append(result)
    return dict(
        arm=arm,
        seed=seed,
        episodes=episodes,
        final=agent.lm.ledger() if agent.lm is not None else life.topology(agent.brain),
    )


def summarize(rows):
    """Pool successes and resource totals, retaining failed intervals and censored switches."""
    scored = [score(r) for r in rows]
    series = [ev for s in scored for ev in s["switches"]]
    readings = [
        (ep["start"], ep["stop"], n)
        for row, s in zip(rows, scored, strict=True)
        for ep, n in zip(row["episodes"], s["hits"], strict=True)
    ]
    count = sum(n for _, _, n in readings)
    episodes = [e for r in rows for e in r["episodes"]]
    cpu = sum(e["cpu_ns"] for e in episodes)
    cap = 4 * duel.TRIALS

    def timing(key):
        times = [r[key] for r in series]
        capped = [t if t is not None else cap for t in times]
        return dict(
            by96=sum(n <= 96 for n in capped),
            unresolved=times.count(None),
            capped_mean=statistics.mean(capped),
            capped_median=statistics.median(capped),
        )

    def old(key):
        counts = {field: sum(s[key][field] for s in scored) for field in scored[0][key]}
        n = counts["learned"]
        return dict(**counts, retention=counts["retained"] / n if n else None)

    return dict(
        lives=len(rows),
        decisions=len(episodes) * duel.TRIALS,
        accuracy=count / (len(episodes) * duel.TRIALS),
        switches=len(series),
        early_hits=sum(r["first24"] for r in series),
        first24=sum(r["first24"] for r in series) / (24 * len(series)),
        recovery=timing("recovery"),
        sustained=timing("sustained"),
        clean=old("old"),
        windows=old("context"),
        cpu_s=cpu / 1e9,
        cpu_ms_per_success=cpu / (1e6 * count) if count else None,
        measured_intervals=sum(meter.interval(a, b) is not None for a, b, _ in readings),
        **meter.pool(readings),
        **{
            k: sum(ep["work"].get(k, 0) for ep in episodes)
            for k in (
                "reviews",
                "changes",
                "lessons",
                "edges_written",
                "accepted",
                "qualified_lessons",
                "private_sweeps",
                "lesson_sweeps",
                "graph_sweep_edges",
            )
        },
    )


def panel(runs, seeds):
    if [(r["seed"], r["arm"]) for r in runs] != list(order(seeds)):
        raise ValueError("incomplete or out-of-order panel")
    for seed in seeds:
        lives = {r["arm"]: r for r in runs if r["seed"] == seed}
        for raw, read in zip(lives["raw"]["episodes"], lives["readonly"]["episodes"], strict=True):
            if any(
                cd.canonical_json(raw.get(key)) != cd.canonical_json(read.get(key))
                for key in ("actions", "probe", "windows", "decision", "before")
            ):
                raise ValueError("read-only review changed behavior")
    return {a: summarize([r for r in runs if r["arm"] == a]) for a in ARMS}


def order(seeds):
    for index, seed in enumerate(seeds):
        shift = index % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            yield seed, arm


def verify(path):
    def check(body):
        if body["summary"] != panel(body["runs"], body["seeds"]):
            return "recorded metrics do not match actions and meter readings"
        return None

    ok, message = cd.Receipt.verify(path, sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    print(message)


def run(path, seeds=SEEDS, *, require_energy=False):
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or path.exists():
        raise ValueError("need unique nonnegative seeds and a fresh output path")
    torch.set_num_threads(1)
    files = sources()
    initial = cd.Receipt.build(KIND, {}, files).source
    if require_energy:
        start = meter.sample()
        time.sleep(0.25)
        if meter.interval(start, meter.sample()) is None:
            raise RuntimeError("no advancing Linux RAPL CPU package readings")
    for arm in ARMS:
        trial(arm, 9001)
    runs = []
    for seed, arm in order(seeds):
        row = trial(arm, seed, require_energy=require_energy)
        runs.append(row)
        print(seed, arm, score(row)["switches"], flush=True)
    summary = panel(runs, seeds)
    if require_energy and any(s["joules_per_success"] is None for s in summary.values()):
        raise RuntimeError("incomplete energy panel")
    body = dict(
        execution=life.provenance.environment(),
        seeds=seeds,
        warmup=9001,
        runs=runs,
        gain=selective.GAIN,
        review_limit=selective.REVIEW_LIMIT,
        summary=summary,
    )
    receipt = cd.Receipt.build(KIND, body, files)
    if receipt.source != initial:
        raise RuntimeError("benchmark changed during execution")
    receipt.write(path)
    verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--require-energy", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        run(args.out, args.seeds, require_energy=args.require_energy)
