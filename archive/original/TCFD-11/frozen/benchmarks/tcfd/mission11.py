"""Paced TCFD 11 dialogue with a matched dense control for automatic rereads.

08 defines tasks and visible-answer scores. 09 defines pacing, generation counts
and checkpoints. The sparse/dense comparison concerns controller work, not watts.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmarks.tcfd import mission08, mission09, mission10, model08, score08
from benchmarks.tcfd.native11 import HEARTBEAT, VIEWS

FORMAT = "tcfd11-dialogue-v1"
WORK = ("frames", "previews", "private_sweeps", "suppressions")


def _agents(out, model_path):
    from benchmarks.tcfd.agent11 import Agent11

    model = model08.load_model(model_path)
    if model is None:
        raise ValueError("a local GGUF is required")
    meter = mission09._Meter(model)
    agents = {}
    for view in VIEWS:
        root = out / view
        root.mkdir(mode=0o700)
        agents[view] = Agent11(meter, root, mode="tcfd11", view=view, seed=21, online=False)
    return agents, meter


def _sources(out):
    pins = mission10._sources(out)
    here = Path(__file__)
    if here.name not in pins:  # python -m runs the driver as __main__.
        content = here.read_bytes()
        (out / "source" / here.name).write_bytes(content)
        pins[here.name] = hashlib.sha256(content).hexdigest()
    return pins


def _order(minute):
    i = (minute - 1) % len(VIEWS)
    return VIEWS[i:] + VIEWS[:i]


def _initial(header):
    return dict(
        **header,
        minutes=0,
        updated_utc_s=header["start_utc_s"],
        complete=False,
        state="running",
        gaps=[],
        strict_horizons=[],
        strict_metrics={view: [] for view in VIEWS},
        current={
            view: dict(
                **mission08._counters("hybrid"),
                **dict.fromkeys(WORK, 0),
                calls=0,
                skipped=0,
                native_decisions=0,
                native_violations=0,
                native_violation_rate=None,
                suppression_rate=None,
                suppressed_disagreements=0,
                drift_rate=None,
                violation_rate=None,
            )
            for view in VIEWS
        },
    )


def _record(report, row):
    """Keep native misalignment separate from failures of the visible dialogue."""
    for view, turn in row["turns"].items():
        counts = report["current"][view]
        n = counts["opportunities"]
        for step in turn["response"]["trace"]:
            if step["tool"] != "TCFD":
                continue
            tool = step["origin"] == "tool"
            n += tool
            if (
                step["reads"] not in (0, 1)
                or step["suppressions"] not in (0, 1)
                or step["reads"] + step["suppressions"] > int(tool)
                or (step["suppressions"] and view != "auto")
            ):
                raise ValueError("invalid reread or suppression")
            if step["suppressions"]:
                if step.get("settled") not in (0, 1):
                    raise ValueError("missing suppressed motor diagnostic")
                counts["suppressed_disagreements"] += int(step["settled"] != step["action"])
            counts["native_decisions"] += 1
            counts["native_violations"] += step["violation"]
            for key in WORK:
                counts[key] += step[key]
        if n:
            counts["suppression_rate"] = counts["suppressions"] / n
        if counts["native_decisions"]:
            counts["native_violation_rate"] = (
                counts["native_violations"] / counts["native_decisions"]
            )
    # Also captures the added effort counters at each scheduled checkpoint.
    mission09._record(report, row)


def _turn(agent, meter, task):
    native = agent.native
    suppressions, violations = native.policy.suppressions, native.violations
    turn = mission09._turn(agent, meter, task)
    trace = [s for s in turn["response"]["trace"] if s["tool"] == "TCFD"]
    if (
        sum(s["suppressions"] for s in trace) != native.policy.suppressions - suppressions
        or sum(s["violation"] for s in trace) != native.violations - violations
    ):
        raise ValueError("native counters and trace disagree")
    return turn


def _slots(agents, meter, started, utc):
    for minute in range(1, max(mission09.HORIZONS) + 1):
        time.sleep(max(0, started + 60 * minute - time.monotonic()))
        elapsed, stamp = time.monotonic() - started, time.time()
        if not mission09._on_time(minute, elapsed, stamp - utc):
            yield dict(after=minute - 1, utc_s=stamp, elapsed_s=elapsed, reason="deadline")
            return
        task = mission08.question(minute)
        order = _order(minute)
        turns = {view: _turn(agents[view], meter, task) for view in order}
        yield dict(
            minute=minute,
            elapsed_s=elapsed,
            utc_s=stamp,
            end_utc_s=time.time(),
            order=order,
            task=task,
            turns=turns,
        )


def run(out, model_path=None):
    """Retain one live session per view. A missed deadline ends the recorded prefix."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dialogues.jsonl"
    if path.exists() or (out / "status.json").exists():
        raise FileExistsError("use a new mission directory")
    mission08._measures()
    agents, meter = _agents(out, model_path)
    pins = _sources(out)
    with path.open("x", encoding="utf-8") as log:
        started, utc = time.monotonic(), time.time()
        header = dict(
            format=FORMAT,
            clock="wall",
            model_sha256=meter.digest,
            receipt_sha256=score08.PINS[score08.SIM],
            source_sha256=pins,
            start_utc_s=utc,
            timeout_s=mission08.TIMEOUT_S,
            start_slack_s=mission08.SLACK_S,
            native_seed=21,
            heartbeat=HEARTBEAT,
        )
        report = _initial(header)
        mission08._write(log, header)
        mission08._publish(out, report)
        try:
            for row in _slots(agents, meter, started, utc):
                mission08._write(log, row)
                if "reason" in row:
                    report["gaps"].append(row)
                    report["state"] = "interrupted"
                else:
                    _record(report, row)
                mission08._publish(out, report)
        except BaseException as error:
            report["state"] = "interrupted"
            report["gaps"].append(
                dict(after=report["minutes"], utc_s=time.time(), reason=type(error).__name__)
            )
            mission08._publish(out, report)
            raise
    return report


def verify(out):
    """Check the published prefix without loading weights or altering the log."""
    out = Path(out)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    with (out / "dialogues.jsonl").open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header["format"] != FORMAT or header["receipt_sha256"] != score08.PINS[score08.SIM]:
            raise ValueError("unexpected mission protocol")
        pins = header["source_sha256"]
        if Path(__file__).name not in pins:
            raise ValueError("mission source missing")
        for name, digest in pins.items():
            if Path(name).name != name or not name.endswith(".py"):
                raise ValueError("unexpected source path")
            content = (out / "source" / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError("source mismatch")
        check = _initial(header)
        for minute in range(1, status["minutes"] + 1):
            row = json.loads(next(stream))
            task = mission08.question(minute)
            if row["minute"] != minute or row["task"] != task:
                raise ValueError("unexpected schedule")
            if tuple(row["order"]) != _order(minute) or list(row["turns"]) != row["order"]:
                raise ValueError("unexpected policy order")
            if not mission09._on_time(
                minute, row["elapsed_s"], row["utc_s"] - header["start_utc_s"]
            ):
                raise ValueError("late slot")
            for turn in row["turns"].values():
                if turn["score"] != mission08.assess(task, turn["response"], turn["elapsed_s"]):
                    raise ValueError("score mismatch")
            _record(check, row)
        if status["gaps"]:
            gap = status["gaps"][0]
            if gap["after"] != check["minutes"] or check["complete"]:
                raise ValueError("invalid gap")
            if gap["reason"] == "deadline" and gap != json.loads(next(stream)):
                raise ValueError("deadline mismatch")
            check.update(state="interrupted", gaps=[gap])
    if check != status:
        raise ValueError("aggregate mismatch")
    return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify", action="store_true", help="Audit the published prefix only")
    args = parser.parse_args()
    result = verify(args.out) if args.verify else run(args.out, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
