"""TCFD 06. Compare goal memory against a matched ablation and four baselines."""

import argparse
import copy
import json
import time
from pathlib import Path

from benchmarks.tcfd import drift, tracker05

FORMAT = "tcfd-06-v1"
ARMS = ("raw", "selective", "guarded", "adaptive", "lm", "disabled")
VIEWS = ("recent", "anchored")
TRAINING_EPISODES = tracker05.TRAINING_EPISODES
ALARM_AT = tracker05.ALARM_AT


def acquire(seed):
    """Train five policies once each. Only switch off goal memory after acquisition."""
    from benchmarks.tcfd import adaptive, goal06, guarded, selective

    policies = {}
    for arm in ARMS:
        if arm == "disabled":
            continue
        if arm == "adaptive":
            agent = adaptive.Adaptive(seed)
        elif arm == "guarded":
            agent = guarded.Guarded(seed)
        elif arm == "selective":
            agent = selective.Selective(seed, repair=True)
        else:
            agent = drift.duel.Participant(arm, seed)
        stream = drift.duel.stream(seed, False)
        for _ in range(TRAINING_EPISODES):
            agent.cycle(next(stream)[1])
        for view in VIEWS:
            if arm == "adaptive":
                for variant in ("adaptive", "disabled"):
                    policies[f"{variant}_{view}"] = goal06.GoalFrozen(
                        copy.deepcopy(agent), view, enabled=variant == "adaptive"
                    )
            else:
                policies[f"{arm}_{view}"] = drift.Frozen(copy.deepcopy(agent), view)
    return {f"{a}_{v}": policies[f"{a}_{v}"] for a in ARMS for v in VIEWS}


def _runner():
    # tracker05 creates an isolated writer. Configure its reader and writer together.
    driver = tracker05._runner()
    driver.FORMAT = FORMAT
    driver.ARMS = ARMS
    driver.VIEWS = VIEWS
    driver.acquire = acquire
    driver.time = time
    driver.status = status
    return driver


def status(path):
    """Reconstruct passive alarms from committed choices, without loading the learners."""
    with Path(path).open(encoding="utf-8") as stream:
        report, rows = _runner()._read(stream)
    if report["legacy"]:
        raise ValueError("use the original tracker for legacy logs")
    tracker05._monitor(rows, report)
    return report


def record(path, *, seed=None, resume=False, simulate=False):
    """Replay prior state for a new segment. Never mix simulated, 05 or real 06 logs."""
    if resume:
        old = status(path)
        if old["clock"] != "wall" or old["active_complete"]:
            raise ValueError("only unfinished TCFD 06 wall logs can resume")
    elif seed is None:
        seed = 21
    return _runner().record(path, seed=seed, resume=resume, simulate=simulate)


def panel(paths):
    """Share the 05 pooling rules while requiring all twelve 06 policy views."""
    aggregator = drift.duel.life.load("tcfd/tracker05.py")
    aggregator.status = status
    return aggregator.panel(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wall-log", type=Path)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--simulate", type=Path)
    mode.add_argument("--status", type=Path)
    mode.add_argument("--panel", nargs="+", type=Path)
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
