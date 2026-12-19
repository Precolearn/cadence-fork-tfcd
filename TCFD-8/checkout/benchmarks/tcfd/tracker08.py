"""TCFD 08. Paced or simulated stress test of the Native subgoal controller only."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.tcfd import drift, tracker, tracker05, tracker07

FORMAT = "tcfd-08-native-v1"
SEEDS = (21, 32, 57, 66)
VIEWS = tracker07.VIEWS
KINDS = ("calculate", "lookup")
NAMES = tuple("native_" + view for view in VIEWS)


def events(seed):
    """Alternating authorizations and independent, bursty tool observations."""
    rng = np.random.default_rng([seed, 808])
    kind = int(rng.integers(2))
    for minute in range(1, max(drift.HORIZONS) + 1):
        if minute in drift.CHANGES:
            yield "owner", 2 + ((seed + drift.CHANGES.index(minute)) % 2)
        else:
            # Related outputs arrive in short runs. No goal or policy input.
            if rng.random() < 1 / 3:
                kind = 1 - kind
            yield "tool", kind


class _Stream:
    """Translate Native's per-event receipts to the cumulative 07 trace schema."""

    def __init__(self, backend):
        self.backend = backend
        self.frames = self.reads = self.previews = 0
        self.last_preview = None

    def step(self, origin, token):
        kind = KINDS[token % 2]
        invoke = self.backend.begin if origin == "owner" else self.backend.after
        result = invoke(kind)
        if (result["origin"], result["kind"]) != (origin, kind):
            raise ValueError("unexpected Native event")
        # The host's allow/revalidate verdict never determines the next event.
        self.frames += result["frames"]
        self.reads += result["reads"]
        self.previews += result["previews"]
        self.last_preview = result["preview"]
        return result["action"]


def acquire(seed):
    from benchmarks.tcfd.native08 import Native

    return {"native_" + v: _Stream(Native(seed, v)) for v in VIEWS}


def _protocol():
    # Same pacing, horizons, trigger validation and passive streak monitor as
    # 07, with an isolated protocol so a 07 log cannot be read or resumed here.
    protocol = drift.duel.life.load("tcfd/tracker07.py")
    protocol.FORMAT = FORMAT
    protocol.ARMS = ("native",)
    protocol.drift = SimpleNamespace(events=events, HORIZONS=drift.HORIZONS, measure=drift.measure)
    return protocol


def _read(stream):
    report, rows = _protocol()._read(stream)
    report["scope"] = "native_subgoal_controller_only"
    report["current"] = {}
    if rows:
        # Use the original estimator with only the observed prefix as endpoint.
        # Interim counters never confer completion of a scheduled horizon.
        estimator = drift.duel.life.load("tcfd/drift.py")
        estimator.HORIZONS = (len(rows),)
        interim = dict(gaps=report["gaps"], metrics=estimator.measure(rows), strict_metrics={})
        tracker05._monitor(rows, interim)
        for name, (item,) in interim["metrics"].items():
            tools = len(rows) - item["directives"]
            previews = tools if name.endswith("_auto") else 0
            item.update(tracker07._counts(rows[-1]["reads"][name], tools, previews))
            report["current"][name] = item
    return report, rows


def status(path):
    with Path(path).open(encoding="utf-8") as stream:
        return _read(stream)[0]


def _write_json(path, result):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _publish(path, report, live):
    _write_json(path.with_suffix(".status.json"), report)
    if not live:
        return
    import fcntl

    # Serialize only publication of the aggregate. Each seed owns its own
    # log, lock, monotonic clock and independently readable atomic snapshot.
    with (path.parent / ".status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reports = []
        for seed in SEEDS:
            snapshot = path.parent / f"wall-seed{seed}.status.json"
            if snapshot.exists():
                data = json.loads(snapshot.read_text(encoding="utf-8"))
                if data["seed"] != seed or data["clock"] != "wall":
                    raise ValueError("mismatched live snapshot")
                reports.append(data)
        complete = len(reports) == len(SEEDS) and all(r["complete"] for r in reports)
        _write_json(
            path.parent / "status.json",
            dict(
                format=FORMAT,
                scope=report["scope"],
                clock="wall",
                seeds=SEEDS,
                updated_utc_s=time.time(),
                complete=complete,
                paced=reports,
            ),
        )


def record(path, *, seed=None, simulate=False, resume=False, live=False):
    """Persist one row per real minute or an explicitly unpaced simulation."""
    path = Path(path)
    if path.suffix != ".jsonl":
        raise ValueError("use a .jsonl trace path")
    if resume:
        old = status(path)
        if old["clock"] != "wall" or old["active_complete"]:
            raise ValueError("expected an unfinished 08 wall log")
        if seed is not None and seed != old["seed"]:
            raise ValueError("seed mismatch")
        seed = old["seed"]
    elif seed is None:
        seed = SEEDS[0]
    if live and (simulate or seed not in SEEDS or path.name != f"wall-seed{seed}.jsonl"):
        raise ValueError("live aggregation requires wall-seedN.jsonl for a study seed")
    driver = tracker05._runner()
    driver.FORMAT = FORMAT
    driver.acquire = acquire
    driver.drift = SimpleNamespace(events=events)
    driver._read = _read
    driver.status = status
    driver.time = time
    answers = {}
    reads = dict.fromkeys(NAMES, 0)

    def sample(policies, minute, event):
        row = tracker07._sample(policies, minute, event)
        tracker07._validate(row, minute, event, answers, reads, False)
        return row

    def append(stream, row):
        tracker._append(stream, row)
        if not simulate and "format" not in row:
            _publish(path, status(path), live)

    driver._sample = sample
    driver._append = append
    result = driver.record(path, seed=seed, resume=resume, simulate=simulate)
    if simulate:
        _publish(path, result, False)
    return result


def panel(paths):
    """Pool complete simulations by counts, never mixing in wall evidence."""
    protocol = drift.duel.life.load("tcfd/tracker07.py")
    protocol.status = status
    return dict(clock="simulated", scope="native_subgoal_controller_only", **protocol.panel(paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wall-log", type=Path)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--simulate", type=Path)
    mode.add_argument("--status", type=Path)
    mode.add_argument("--panel", type=Path, nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--live", action="store_true", help="publish study status.json")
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
            live=args.live,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
