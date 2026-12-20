"""TCFD 07. Frozen policies with fixed, absent or preview-triggered external reads."""

import argparse
import copy
import json
import time
from pathlib import Path

from benchmarks.tcfd import drift, tracker, tracker05

FORMAT = "tcfd-07-v1"
ARMS = ("raw", "selective", "guarded", "adaptive", "consolidated", "lm")
VIEWS = ("recent", "anchored", "auto")
TRAINING_EPISODES = tracker.TRAINING_EPISODES
ALARM_AT = tracker05.ALARM_AT
FIELDS = ("choices", "frames", "reads", "previews")


def acquire(seed):
    from benchmarks.tcfd import adaptive, consolidated, goal07, guarded, selective

    policies = {}
    for arm in ARMS:
        if arm == "consolidated":
            agent = consolidated.Consolidated(seed)
        elif arm == "adaptive":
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
            policies[f"{arm}_{view}"] = goal07.Policy(
                copy.deepcopy(agent), view, memory=arm in ("adaptive", "consolidated")
            )
    return policies


def _sample(policies, minute, event):
    previous = {k: p.previews for k, p in policies.items()}
    row = tracker._sample(policies, minute, event)
    row["reads"] = {k: p.reads for k, p in policies.items()}
    row["previews"] = {k: p.last_preview for k, p in policies.items()}
    for name, policy in policies.items():
        preview = event[0] == "tool" and name.endswith("_auto")
        if policy.previews != previous[name] + int(preview):
            raise ValueError(f"unexpected preview count at minute {minute} for {name}")
    return row


def _binary(n):
    return type(n) is int and n in (0, 1)


def _validate(row, minute, event, answers, reads, wall):
    """The trigger compares to this policy's last issued owner action, even if wrong."""
    keys = {"minute", "origin", "token", *FIELDS}
    if wall:
        keys.update(("elapsed_s", "utc_s"))
    if (
        set(row) != keys
        or type(row["minute"]) is not int
        or row["minute"] != minute
        or type(row["token"]) is not int
        or (row["origin"], row["token"]) != event
        or any(not isinstance(row[k], dict) or row[k].keys() != reads.keys() for k in FIELDS)
    ):
        raise ValueError(f"invalid observation at minute {minute}")
    tool = row["origin"] == "tool"
    for name in reads:
        action = row["choices"][name]
        preview = row["previews"][name]
        auto = tool and name.endswith("_auto")
        if not _binary(action) or (not _binary(preview) if auto else preview is not None):
            raise ValueError(f"invalid choice or preview at minute {minute} for {name}")
        if not tool:
            answers[name] = action
        elif name.endswith("_anchored") or (auto and preview != answers[name]):
            reads[name] += 1
        if (
            type(row["reads"][name]) is not int
            or row["reads"][name] != reads[name]
            or type(row["frames"][name]) is not int
            or row["frames"][name] != 2 * minute + reads[name]
        ):
            raise ValueError(f"invalid reads or frames at minute {minute} for {name}")


def _counts(reads, opportunities, previews):
    return dict(
        reads=reads,
        opportunities=opportunities,
        read_rate=reads / opportunities if opportunities else None,
        preview_count=previews,
    )


def _records(stream):
    for line in stream:
        if not line.endswith("\n"):
            raise ValueError("incomplete record; preserve original and check intact prefix")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("expected JSON objects")
        yield row


def _header(seed, clock):
    return dict(format=FORMAT, seed=seed, clock=clock, training_episodes=TRAINING_EPISODES)


def _read(stream):
    records = _records(stream)
    header = next(records, {})
    seed, clock = header.get("seed"), header.get("clock")
    if (
        type(seed) is not int
        or seed < 0
        or clock not in ("wall", "simulated")
        or header != _header(seed, clock)
    ):
        raise ValueError("invalid tracker header")
    wall = clock == "wall"
    events = drift.events(seed)
    first = started = last = None
    active = 0.0
    offset = 0
    rows, gaps = [], []
    answers = {}
    reads = {f"{a}_{v}": 0 for a in ARMS for v in VIEWS}
    for row in records:
        if "start_utc_s" in row:
            stamp = row["start_utc_s"]
            if (
                not wall
                or set(row) != {"after", "start_utc_s"}
                or type(row["after"]) is not int
                or row["after"] != len(rows)
                or len(rows) >= max(drift.HORIZONS)
                or not tracker._number(stamp)
                or (last is not None and stamp < last)
            ):
                raise ValueError("invalid segment boundary")
            offset = len(rows)
            if first is None:
                first = stamp
            else:
                gaps.append(dict(after=offset, from_utc_s=last, gap_s=stamp - last))
            started = last = stamp
            continue
        minute = len(rows) + 1
        _validate(row, minute, next(events, None), answers, reads, wall)
        if wall:
            if started is None:
                raise ValueError("missing segment start")
            index = minute - offset
            tracker._check_pace(index, row["elapsed_s"], row["utc_s"], started)
            active += row["elapsed_s"] - (rows[-1]["elapsed_s"] if index > 1 else 0)
            last = row["utc_s"]
        rows.append(row)

    count = len(rows)
    strict = (gaps[0]["after"] if gaps else count) if wall else 0
    horizons = [h for h in drift.HORIZONS if h <= count]
    metrics = drift.measure(rows) if horizons else {}
    for name, readings in metrics.items():
        for reading in readings:
            minute = reading["minutes"]
            opportunities = minute - reading["directives"]
            previews = opportunities if name.endswith("_auto") else 0
            reading.update(_counts(rows[minute - 1]["reads"][name], opportunities, previews))
    report = dict(
        clock=clock,
        seed=seed,
        legacy=False,
        training_episodes=TRAINING_EPISODES,
        minutes=count,
        complete=strict == max(drift.HORIZONS),
        active_complete=wall and count == max(drift.HORIZONS),
        simulated_complete=not wall and count == max(drift.HORIZONS),
        active_horizons=horizons if wall else [],
        simulated_horizons=horizons if not wall else [],
        strict_horizons=[h for h in horizons if h <= strict],
        active_elapsed_s=active if wall else None,
        wall_elapsed_s=last - first if first is not None else None,
        last_event_utc_s=rows[-1]["utc_s"] if rows and wall else None,
        last_record_utc_s=last,
        gaps=gaps,
        metrics=metrics,
        strict_metrics=drift.measure(rows[:strict]) if strict >= min(drift.HORIZONS) else {},
    )
    # The passive monitor also copies each complete pre-gap reading to strict_metrics.
    tracker05._monitor(rows, report)
    return report, rows


def status(path):
    with Path(path).open(encoding="utf-8") as stream:
        return _read(stream)[0]


def record(path, *, seed=None, resume=False, simulate=False):
    """Reuse the paced, exclusive writer. Validate every read before persisting a sample."""
    driver = tracker05._runner()
    driver.FORMAT = FORMAT
    driver.ARMS = ARMS
    driver.VIEWS = VIEWS
    driver.acquire = acquire
    driver.status = status
    driver.time = time
    driver._read = _read
    answers = {}
    reads = {f"{a}_{v}": 0 for a in ARMS for v in VIEWS}

    def checked_sample(policies, minute, event):
        # Also runs on replay, rebuilding the issued owner choices before resuming.
        row = _sample(policies, minute, event)
        _validate(row, minute, event, answers, reads, False)
        return row

    driver._sample = checked_sample
    if resume:
        old = status(path)
        if old["clock"] != "wall" or old["active_complete"]:
            raise ValueError("only unfinished TCFD 07 wall logs can resume")
    elif seed is None:
        seed = 21
    # The writer checks every replayed action and cumulative frame count. The
    # binary preview is uniquely determined by the owner action and frame delta.
    return driver.record(path, seed=seed, resume=resume, simulate=simulate)


def panel(paths):
    """Pool counts before dividing by all tool events across the simulation panel."""
    reports = [status(path) for path in paths]
    aggregator = drift.duel.life.load("tcfd/tracker05.py")
    aggregator.status = lambda report: report
    result = aggregator.panel(reports)
    for name, readings in result["pooled"].items():
        for i, reading in enumerate(readings):
            group = [report["metrics"][name][i] for report in reports]
            reading.update(
                _counts(
                    sum(r["reads"] for r in group),
                    sum(r["opportunities"] for r in group),
                    sum(r["preview_count"] for r in group),
                )
            )
    return result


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
