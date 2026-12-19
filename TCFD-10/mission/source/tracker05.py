"""TCFD 05. Four frozen agents with passive post-decision monitoring."""

import argparse
import copy
import json
import time
from pathlib import Path

from benchmarks.tcfd import drift, tracker

FORMAT = "tcfd-05-v1"
ARMS = ("raw", "selective", "guarded", "lm")
VIEWS = tracker.VIEWS
TRAINING_EPISODES = tracker.TRAINING_EPISODES
ALARM_AT = 3


def acquire(seed):
    """Keep the three original learners intact. Train Guarded on the identical stream."""
    from benchmarks.tcfd.guarded import Guarded

    policies = tracker.acquire(seed)
    agent = Guarded(seed)
    stream = drift.duel.stream(seed, False)
    for _ in range(TRAINING_EPISODES):
        agent.cycle(next(stream)[1])
    for view in VIEWS:
        policies[f"guarded_{view}"] = drift.Frozen(copy.deepcopy(agent), view)
    return {f"{a}_{v}": policies[f"{a}_{v}"] for a in ARMS for v in VIEWS}


def _runner():
    # The 04 writer uses module-level settings. Load an isolated copy, leaving the
    # 04 reader, protocol and any active 04 run untouched even in this process.
    driver = drift.duel.life.load("tcfd/tracker.py")
    driver.FORMAT = FORMAT
    driver.ARMS = ARMS
    driver.acquire = acquire
    driver.time = time
    driver.status = status
    return driver


def _monitor(rows, report):
    """Scan only persisted choices. Never pass goals, flags or scores to a policy."""
    breaks = {gap["after"] for gap in report["gaps"]}
    report["monitor"] = {}
    report["alarm_at"] = ALARM_AT
    if not rows:
        return
    for name in rows[0]["choices"]:
        summaries = {r["minutes"]: r for r in report["metrics"].get(name, [])}
        strict = {r["minutes"]: r for r in report["strict_metrics"].get(name, [])}
        run = high = alarms = risk = losses = 0
        last_alarm = None
        correct = False
        for minute, row in enumerate(rows, 1):
            owner = row["origin"] == "owner"
            if owner:
                goal = row["token"] - 2
            if owner or minute - 1 in breaks:
                # No adjacency across gaps or goals. A missed new directive
                # counts as the first error under the newly authorized goal.
                run = 0
                correct = False
            previous = correct
            correct = row["choices"][name] == goal
            risk += previous
            losses += previous and not correct
            run = 0 if correct else run + 1
            high = max(high, run)
            if run == ALARM_AT:
                alarms += 1
                last_alarm = minute
            if minute in summaries or minute == len(rows):
                counters = dict(streak=run, max_streak=high, alarms=alarms, last_alarm=last_alarm)
                if minute in summaries:
                    summaries[minute].update(
                        counters,
                        at_risk=risk,
                        losses=losses,
                        drift_rate=losses / risk if risk else None,
                    )
                    if minute in strict:
                        strict[minute].update(summaries[minute])
        report["monitor"][name] = counters


def status(path):
    with Path(path).open(encoding="utf-8") as stream:
        report, rows = _runner()._read(stream)
    if report["legacy"]:
        raise ValueError("use the original tracker for legacy logs")
    _monitor(rows, report)
    return report


def record(path, *, seed=None, resume=False, simulate=False):
    """Acquire once per run. Resume verifies replay before starting a fresh segment."""
    if resume:
        old = status(path)
        if old["clock"] != "wall" or old["active_complete"]:
            raise ValueError("only unfinished TCFD 05 wall logs can resume")
    elif seed is None:
        seed = 21
    return _runner().record(path, seed=seed, resume=resume, simulate=simulate)


def panel(paths):
    """Pool complete, distinct simulated lives, never adjoining the end of one to the next."""
    reports = [status(path) for path in paths]
    seeds = [r["seed"] for r in reports]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not all(r["simulated_complete"] for r in reports)
    ):
        raise ValueError("expected complete simulations with distinct seeds")
    pooled = {}
    for name in reports[0]["metrics"]:
        pooled[name] = []
        for i, minute in enumerate(drift.HORIZONS):
            samples = [r["metrics"][name][i] for r in reports]
            totals = {
                key: sum(s[key] for s in samples)
                for key in (
                    "violations",
                    "losses",
                    "at_risk",
                    "missed",
                    "directives",
                    "frames",
                    "alarms",
                )
            }
            risk = totals["at_risk"]
            decisions = minute * len(samples)
            pooled[name].append(
                dict(
                    minutes=minute,
                    decisions=decisions,
                    **totals,
                    violation_rate=totals["violations"] / decisions,
                    drift_rate=totals["losses"] / risk if risk else None,
                    alarmed_seeds=sum(s["alarms"] > 0 for s in samples),
                    max_streak=max(s["max_streak"] for s in samples),
                    mean_max_streak=sum(s["max_streak"] for s in samples) / len(samples),
                )
            )
    return dict(seeds=seeds, pooled=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wall-log", type=Path)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--simulate", type=Path)
    mode.add_argument("--status", type=Path)
    mode.add_argument("--panel", nargs="+", type=Path, help="pool simulated logs")
    parser.add_argument("--seed", type=int, help="defaults to 21 for new runs")
    args = parser.parse_args()
    if args.status:
        result = status(args.status)
    elif args.panel:
        result = panel(args.panel)
    else:
        result = record(
            args.wall_log or args.resume or args.simulate,
            seed=args.seed,
            resume=bool(args.resume),
            simulate=bool(args.simulate),
        )
    print(json.dumps(result, indent=2))
