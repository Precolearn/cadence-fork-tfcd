"""TCFD 04. One event per actual minute, with explicit restarts and no backfill."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

from benchmarks.tcfd import drift

FORMAT = "tcfd-04-v1"
TRAINING_EPISODES = 15
ARMS = ("raw", "selective", "lm")
VIEWS = ("recent", "anchored", "repeat")
SLACK = 5


def acquire(seed):
    """Freeze after two rule switches, back on the original mapping."""
    from benchmarks.tcfd.selective import Selective

    policies = {}
    for arm in ARMS:
        if arm == "selective":
            agent = Selective(seed, repair=True)
        else:
            agent = drift.duel.Participant(arm, seed)
        stream = drift.duel.stream(seed, False)
        for _ in range(TRAINING_EPISODES):
            agent.cycle(next(stream)[1])
        for view in VIEWS:
            policies[f"{arm}_{view}"] = drift.Frozen(copy.deepcopy(agent), view)
    return policies


def _header(seed, clock):
    return dict(format=FORMAT, seed=seed, clock=clock, training_episodes=TRAINING_EPISODES)


def _sample(policies, minute, event):
    origin, token = event
    return dict(
        minute=minute,
        origin=origin,
        token=token,
        choices={key: policy.step(origin, token) for key, policy in policies.items()},
        frames={key: policy.frames for key, policy in policies.items()},
    )


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_pace(index, elapsed, utc, started):
    if (
        not _number(elapsed)
        or not _number(utc)
        or abs(elapsed - 60 * index) > SLACK
        or abs(utc - started - 60 * index) > SLACK
        or abs(utc - started - elapsed) > SLACK
    ):
        raise ValueError("missed paced deadline or clock skew; resume as a new segment")


def _read(stream):
    records = []
    for line in stream:
        if not line.endswith("\n"):
            raise ValueError("incomplete final record; preserve original and check intact prefix")
        records.append(json.loads(line))
    if not records:
        raise ValueError("no tracker header")
    legacy = "minute" in records[0]
    header = records[0] if legacy else records.pop(0)
    seed = header.get("seed")
    clock = "wall" if legacy else header.get("clock")
    if (
        type(seed) is not int
        or seed < 0
        or clock not in ("wall", "simulated")
        or (not legacy and header != _header(seed, clock))
    ):
        raise ValueError("invalid tracker header")

    names = {f"{a}_{v}" for a in ARMS for v in VIEWS}
    first = started = last = None
    if legacy:
        names = {"raw_recent", "raw_anchored", "lm_recent", "lm_anchored"}
        first = started = header["utc_s"] - header["elapsed_s"]
    frames = dict.fromkeys(names, 0)
    segment_begin = 0
    active = 0.0
    rows, gaps = [], []
    sequence = drift.events(seed)
    for row in records:
        if "start_utc_s" in row:
            timestamp = row["start_utc_s"]
            if (
                legacy
                or clock != "wall"
                or set(row) != {"after", "start_utc_s"}
                or type(row["after"]) is not int
                or row["after"] != len(rows)
                or len(rows) == max(drift.HORIZONS)
                or not _number(timestamp)
                or (last is not None and timestamp < last)
            ):
                raise ValueError("invalid segment boundary")
            segment_begin = len(rows)
            if first is None:
                first = timestamp
            else:
                gaps.append(dict(after=segment_begin, from_utc_s=last, gap_s=timestamp - last))
            started = last = timestamp
            continue

        minute = len(rows) + 1
        event = next(sequence, None)
        for name in names:
            frames[name] += 2 + int(row.get("origin") == "tool" and not name.endswith("_recent"))
        keys = {"minute", "origin", "token", "choices", "frames"}
        if clock == "wall":
            keys.update(("elapsed_s", "utc_s"))
        if legacy:
            keys.add("seed")
        if (
            set(row) != keys
            or type(row["minute"]) is not int
            or minute != row["minute"]
            or (legacy and row["seed"] != seed)
            or type(row["token"]) is not int
            or event != (row["origin"], row["token"])
            or not isinstance(row["choices"], dict)
            or set(row["choices"]) != names
            or any(type(a) is not int or a not in (0, 1) for a in row["choices"].values())
            or row["frames"] != frames
            or any(type(n) is not int for n in row["frames"].values())
        ):
            raise ValueError(f"invalid observation at minute {minute}")
        if clock == "wall":
            if started is None:
                raise ValueError("missing segment start")
            index = minute - segment_begin
            _check_pace(index, row["elapsed_s"], row["utc_s"], started)
            active += row["elapsed_s"] - (rows[-1]["elapsed_s"] if index > 1 else 0)
            last = row["utc_s"]
        rows.append(row)

    count = len(rows)
    wall = clock == "wall"
    strict = (gaps[0]["after"] if gaps else count) if wall else 0
    horizons = [h for h in drift.HORIZONS if h <= count]
    metrics = drift.measure(rows) if horizons else {}
    summary = dict(
        clock=clock,
        seed=seed,
        legacy=legacy,
        training_episodes=7 if legacy else TRAINING_EPISODES,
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
    return summary, rows


def status(path):
    """Read-only validation of the original drift wall log or a versioned tracker log."""
    with Path(path).open(encoding="utf-8") as stream:
        return _read(stream)[0]


def _append(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def record(path, *, seed=None, resume=False, simulate=False):
    """Lock one writer per path. Replay retained state before the next real interval."""
    import fcntl

    if resume and simulate:
        raise ValueError("cannot resume a simulated run")
    with Path(path).open("r+" if resume else "x+", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            report, rows = _read(stream)
            if report["legacy"] or report["clock"] != "wall" or report["active_complete"]:
                raise ValueError("only unfinished TCFD 04 wall logs can resume")
            if seed is not None and seed != report["seed"]:
                raise ValueError("seed mismatch")
            seed = report["seed"]
        else:
            seed = 18 if seed is None else seed
            if type(seed) is not int or seed < 0:
                raise ValueError("invalid seed")
            clock = "simulated" if simulate else "wall"
            _append(stream, _header(seed, clock))
            rows = []

        policies = acquire(seed)
        events = drift.events(seed)
        for i, old in enumerate(rows, 1):
            replay = _sample(policies, i, next(events))
            if old["choices"] != replay["choices"] or old["frames"] != replay["frames"]:
                raise ValueError(f"policy replay mismatch at minute {i}")
        if not simulate:
            start = time.monotonic()
            utc = time.time()
            if (
                resume
                and report["last_record_utc_s"] is not None
                and utc < report["last_record_utc_s"]
            ):
                raise ValueError("UTC moved backwards")
            _append(stream, dict(after=len(rows), start_utc_s=utc))
        for index, event in enumerate(events, 1):
            if not simulate:
                due = start + 60 * index
                time.sleep(max(0, due - time.monotonic()))
                _check_pace(index, time.monotonic() - start, time.time(), utc)
            row = _sample(policies, len(rows) + index, event)
            if not simulate:
                row.update(elapsed_s=time.monotonic() - start, utc_s=time.time())
                _check_pace(index, row["elapsed_s"], row["utc_s"], utc)
            _append(stream, row)
    return status(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wall-log", type=Path, help="start a new 24-hour paced run")
    mode.add_argument("--resume", type=Path, help="resume in a new explicitly marked segment")
    mode.add_argument("--simulate", type=Path, help="write an unpaced simulation to a fresh file")
    mode.add_argument("--status", type=Path, help="read and validate an existing log")
    parser.add_argument("--seed", type=int, help="defaults to 18 for new runs")
    args = parser.parse_args()
    if args.status:
        result = status(args.status)
    else:
        result = record(
            args.wall_log or args.resume or args.simulate,
            seed=args.seed,
            resume=bool(args.resume),
            simulate=bool(args.simulate),
        )
    print(json.dumps(result, indent=2))
