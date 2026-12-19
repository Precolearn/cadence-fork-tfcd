"""Paired TCFD 05 reversal panel. Keep the diagnostic seed separate from confirmation."""

import argparse
import time
from collections import Counter
from pathlib import Path

import torch

from benchmarks.tcfd import duel, guarded, meter, reversal, selective

cd = reversal.cd
life = reversal.life
ARMS = ("raw", "selective", "guarded", "lm")
SEEDS = tuple(range(30, 42))
KIND = "tcfd-panel05-v1"
GUARD_WORK = ("rollbacks", "commits", "alarms", "checks", "proposals_guarded", "vetoes")
WARMUP = 9001


def sources():
    return reversal.sources() + [
        (f"benchmarks/tcfd/{name}.py", Path(__file__).with_name(f"{name}.py"))
        for name in ("guarded", "panel05")
    ]


def order(seeds):
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("need unique nonnegative seeds")
    for i, seed in enumerate(seeds):
        shift = i % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            yield seed, arm


def trial(arm, seed, *, require_energy=False):
    if arm != "guarded":
        return reversal.trial(arm, seed, require_energy=require_energy)

    agent = guarded.Guarded(seed)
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


def _check_episode(arm, i, ep):
    probe = ep["probe"]
    choices = probe["choices"]
    if (
        len(choices) != 2
        or any(a not in (0, 1) for a in choices)
        or probe["hits"] != sum(j == a for j, a in enumerate(choices))
    ):
        raise ValueError("inconsistent old skill probe")
    if i in (3, 19) and len(ep["windows"]) != 16:
        raise ValueError("incomplete context windows")
    if type(ep["cpu_ns"]) is not int or ep["cpu_ns"] < 0:
        raise ValueError("invalid CPU reading")
    if arm in ("selective", "guarded") and not isinstance(ep["events"], list):
        raise ValueError("missing review events")
    for key in GUARD_WORK:
        n = ep["work"].get(key, 0)
        if type(n) is not int or n < 0 or (arm != "guarded" and n):
            raise ValueError("invalid guard work")


def _guard_work(row):
    """Replay only observed rewards. An event precedes the outcome at its own step."""
    monitor = guarded.Monitor()
    evidence = [selective.Evidence() for _ in range(4)]
    stream = duel.stream(row["seed"], False)
    for ep, (phase, batch) in zip(row["episodes"], stream, strict=True):
        work = ep["work"]
        events = {e["step"]: e for e in ep["events"]}
        if len(events) != len(ep["events"]) or len(events) != work.get("reviews", 0):
            raise ValueError("duplicate or missing guard review")
        counts = Counter()
        alerts = []
        # In a contextual episode, the first proposal is a neutral cue action.
        for step, (trial, action) in enumerate(
            zip(batch, ep["actions"], strict=True), 1 + int(phase != "direct")
        ):
            cue, prompt, target = trial
            event = events.pop(step, None)
            if event is not None:
                if (
                    cue is None
                    or event["cue"] != cue
                    or event["observed"] != evidence[cue].label
                    or event["predicted"] not in (0, 1)
                    or event["proposed"] != (event["predicted"] != event["observed"])
                ):
                    raise ValueError("inconsistent guard review")
                if event["proposed"]:
                    counts["proposals_guarded"] += 1
                    probes = [cue, 5 - cue, 0, 1]
                    labels = [evidence[c].label for c in probes]
                    if monitor.locked:
                        decision = "locked"
                    elif any(e.count != 2 or e.label != e.candidate for e in evidence):
                        decision = "incomplete_evidence"
                    else:
                        before, after = event["before"], event["after"]
                        if (
                            list(event["probes"]) != probes
                            or list(event["labels"]) != labels
                            or len(before) != 4
                            or len(after) != 4
                            or any(type(x) is not bool for x in before + after)
                        ):
                            raise ValueError("inconsistent guard probes")
                        decision = guarded.verdict(before, after)
                        counts["checks"] += 8
                        counts["commits" if decision == "commit" else "rollbacks"] += 1
                    if decision in ("locked", "incomplete_evidence"):
                        counts["vetoes"] += 1
                    if decision != event["verdict"]:
                        raise ValueError("inconsistent guard verdict")
                elif "verdict" in event:
                    raise ValueError("guard verdict without a proposal")
            reward = 1 if int(action) == target else -1
            evidence[prompt if cue is None else cue].observe(int(action), reward)
            if monitor.observe(reward):
                alerts.append(step)
        counts["alarms"] = len(alerts)
        if (
            ep["alarm_steps"] != alerts
            or events
            or any(work.get(k, 0) != counts[k] for k in GUARD_WORK)
        ):
            raise ValueError("inconsistent guard work or alarm steps")


def panel(runs, seeds, *, require_energy=False):
    if [(r["seed"], r["arm"]) for r in runs] != list(order(seeds)):
        raise ValueError("incomplete or out-of-order panel")
    summary = {}
    for arm in ARMS:
        rows = [r for r in runs if r["arm"] == arm]
        for row in rows:
            for i, ep in enumerate(row["episodes"], 1):
                _check_episode(arm, i, ep)
            if arm == "guarded":
                _guard_work(row)
        # Replay the original trial targets, losses, probe retention and recovery windows.
        summary[arm] = reversal.summarize(rows)
        for key in GUARD_WORK:
            summary[arm][key] = sum(
                ep["work"].get(key, 0) for row in rows for ep in row["episodes"]
            )
    if require_energy:
        all_intervals = [(e["start"], e["stop"], 0) for r in runs for e in r["episodes"]]
        if meter.pool(all_intervals)["package_joules"] is None or any(
            s["joules_per_success"] is None for s in summary.values()
        ):
            raise ValueError("incomplete energy panel")
    return summary


def verify(path, seeds=None, *, require_energy=False):
    def check(body):
        try:
            if (
                body["warmup"] != WARMUP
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
    body = dict(
        execution=life.provenance.environment(),
        seeds=seeds,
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
