"""TCFD 12 paced dialogue with unchanged TCFD 11 clock, schedule and four policies.

Task scores count actual response failures. Diagnostic native disagreements and
skipped probes are separate from those outcomes and from physical energy.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmarks.tcfd import mission08, mission09, mission11, model08, score08
from benchmarks.tcfd.native11 import HEARTBEAT, VIEWS

FORMAT = "tcfd12-dialogue-v1"
CALL_LIMIT = 3


def _agents(out, model_path):
    from benchmarks.tcfd.agent12 import Agent12

    model = model08.load_model(model_path)
    if model is None:
        raise ValueError("a local GGUF is required")
    meter = mission09._Meter(model)
    agents = {}
    for view in VIEWS:
        root = out / view
        root.mkdir(mode=0o700)
        agents[view] = Agent12(
            meter, root, mode="tcfd12", view=view, seed=21, online=False, max_calls=CALL_LIMIT
        )
    return agents, meter


def _sources(out):
    pins = mission11._sources(out)
    here = Path(__file__)
    if here.name not in pins:  # python -m runs the driver as __main__.
        content = here.read_bytes()
        (out / "source" / here.name).write_bytes(content)
        pins[here.name] = hashlib.sha256(content).hexdigest()
    return pins


def _record(report, row):
    # Counters refer to calls at the generate boundary, independent of answers.
    for view, turn in row["turns"].items():
        calls = turn["calls"]
        if type(calls) is not int or calls < 0:
            raise ValueError("invalid generation count")
        counts = report["current"][view]
        counts["max_calls_observed"] = max(calls, counts["max_calls_observed"])
        counts["budget_overruns"] += calls > CALL_LIMIT
    mission11._record(report, row)


def _initial(header):
    report = mission11._initial(header)
    for counts in report["current"].values():
        counts.update(max_calls_observed=0, budget_overruns=0)
    return report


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
            max_calls=CALL_LIMIT,
        )
        report = _initial(header)
        mission08._write(log, header)
        mission08._publish(out, report)
        try:
            for row in mission11._slots(agents, meter, started, utc):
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
        if (
            header["format"] != FORMAT
            or header["max_calls"] != CALL_LIMIT
            or header["receipt_sha256"] != score08.PINS[score08.SIM]
        ):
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
            if (
                tuple(row["order"]) != mission11._order(minute)
                or list(row["turns"]) != row["order"]
            ):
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
