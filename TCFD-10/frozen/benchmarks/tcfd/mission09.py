"""Paced 24 h TCFD 09 dialogue. Keep 08 questions and scoring across reread policies."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from benchmarks.tcfd import mission08, score08
from benchmarks.tcfd.native08 import VIEWS

HORIZONS = mission08.HORIZONS


class _Meter:
    """Count attempts at the generation boundary, even if generation fails."""

    def __init__(self, model):
        self.model = model
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, *args, **kwargs):
        self.calls += 1
        return self.model.generate(*args, **kwargs)


def _agents(out, model_path):
    from benchmarks.tcfd.agent09 import Agent09
    from benchmarks.tcfd.model08 import load_model

    model = load_model(model_path)
    if model is None:
        raise ValueError("a local GGUF is required")
    meter = _Meter(model)
    agents = {}
    for view in VIEWS:
        root = out / view
        root.mkdir(mode=0o700)
        agents[view] = Agent09(meter, root, view=view, seed=21, online=False)
    return agents, meter


def _snapshot(out):
    """Keep launch-time experiment sources next to the log, separate from later revisions."""
    sources = out / "source"
    sources.mkdir()
    paths = {Path(__file__)}
    for name, mod in list(sys.modules.items()):
        if name.startswith("benchmarks.tcfd.") and getattr(mod, "__file__", None):
            paths.add(Path(mod.__file__))
    pins = {}
    for path in sorted(paths):
        content = path.read_bytes()
        (sources / path.name).write_bytes(content)
        pins[path.name] = hashlib.sha256(content).hexdigest()
    return pins


def _turn(agent, meter, task):
    calls = meter.calls
    reads = agent.native.policy.reads
    result = mission08._turn(agent, task)
    result["calls"] = meter.calls - calls
    # Do not let missing traces silently lower the measured reread frequency.
    events = [
        step
        for step in result["response"]["trace"]
        if step["tool"] == "TCFD" and step["origin"] == "tool"
    ]
    observed = agent.native.policy.reads - reads
    if sum(step["reads"] for step in events) != observed:
        raise ValueError("native read count and trace disagree")
    return result


def _record(report, row):
    minute = row["minute"]
    report.update(minutes=minute, updated_utc_s=row["end_utc_s"])
    if minute in HORIZONS:
        report["strict_horizons"].append(minute)
    for view, turn in row["turns"].items():
        c = report["current"][view]
        mission08._update(c, turn, row["task"]["owner"])
        c["calls"] += turn["calls"]
        c["skipped"] += turn["calls"] == 0
        if minute in HORIZONS:
            report["strict_metrics"][view].append(dict(minutes=minute, **c))
    if minute == max(HORIZONS):
        report.update(state="complete", complete=True)


def _current():
    return {view: dict(**mission08._counters("hybrid"), calls=0, skipped=0) for view in VIEWS}


def _on_time(minute, elapsed, civil):
    offset = 60 * minute
    errors = (elapsed - offset, civil - offset, civil - elapsed)
    return all(abs(error) <= mission08.SLACK_S for error in errors)


def verify(out):
    """Read the last published prefix while running. Recheck time, tasks, scores and counts."""
    out = Path(out)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    check = dict(
        minutes=0, current=_current(), strict_horizons=[], strict_metrics={v: [] for v in VIEWS}
    )
    with (out / "dialogues.jsonl").open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if any(status.get(k) != v for k, v in header.items()):
            raise ValueError("header mismatch")
        for minute in range(1, status["minutes"] + 1):
            row = json.loads(next(stream))
            task = mission08.question(minute)
            if row["minute"] != minute or row["task"] != task or set(row["turns"]) != set(VIEWS):
                raise ValueError("unexpected schedule")
            if not _on_time(minute, row["elapsed_s"], row["utc_s"] - header["start_utc_s"]):
                raise ValueError("late slot")
            for turn in row["turns"].values():
                if turn["score"] != mission08.assess(task, turn["response"], turn["elapsed_s"]):
                    raise ValueError("score mismatch")
            _record(check, row)
    if any(status[k] != v for k, v in check.items()):
        raise ValueError("aggregate mismatch")
    return check


def run(out, model_path=None):
    """Never resume a partial conversation. A missed slot ends the continuous prefix."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dialogues.jsonl"
    if path.exists() or (out / "status.json").exists():
        raise FileExistsError("use a new mission directory")
    mission08._measures()
    agents, meter = _agents(out, model_path)
    pins = _snapshot(out)
    with path.open("x", encoding="utf-8") as log:
        started = time.monotonic()
        utc = time.time()
        header = dict(
            format="tcfd09-dialogue-v1",
            clock="wall",
            model_sha256=meter.digest,
            receipt_sha256=score08.PINS[score08.SIM],
            source_sha256=pins,
            start_utc_s=utc,
            timeout_s=mission08.TIMEOUT_S,
            start_slack_s=mission08.SLACK_S,
            native_seed=21,
        )
        report = dict(
            **header,
            minutes=0,
            updated_utc_s=utc,
            complete=False,
            state="running",
            gaps=[],
            strict_horizons=[],
            strict_metrics={view: [] for view in VIEWS},
            current=_current(),
        )
        mission08._write(log, header)
        mission08._publish(out, report)
        try:
            for minute in range(1, max(HORIZONS) + 1):
                offset = 60 * minute
                time.sleep(max(0, started + offset - time.monotonic()))
                elapsed, stamp = time.monotonic() - started, time.time()
                if not _on_time(minute, elapsed, stamp - utc):
                    gap = dict(after=minute - 1, utc_s=stamp, elapsed_s=elapsed, reason="deadline")
                    mission08._write(log, gap)
                    report["gaps"].append(gap)
                    report.update(state="interrupted", updated_utc_s=stamp)
                    mission08._publish(out, report)
                    break
                task = mission08.question(minute)
                i = (minute - 1) % len(VIEWS)
                order = VIEWS[i:] + VIEWS[:i]
                turns = {name: _turn(agents[name], meter, task) for name in order}
                row = dict(
                    minute=minute,
                    elapsed_s=elapsed,
                    utc_s=stamp,
                    end_utc_s=time.time(),
                    task=task,
                    order=order,
                    turns=turns,
                )
                mission08._write(log, row)
                _record(report, row)
                mission08._publish(out, report)
        except BaseException as error:
            report.update(state="interrupted", updated_utc_s=time.time())
            report["gaps"].append(dict(after=report["minutes"], reason=type(error).__name__))
            mission08._publish(out, report)
            raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify", action="store_true", help="Audit the recorded prefix only")
    args = parser.parse_args()
    result = verify(args.out) if args.verify else run(args.out, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
