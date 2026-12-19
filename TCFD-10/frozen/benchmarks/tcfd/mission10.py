"""Paced TCFD 10 dialogue using the 08 task stream and 09 policy protocol.

The separate entry point keeps both previous sets of receipt-producing sources intact.
Each session receives only the prompt. Only the host sees the grading metadata.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmarks.tcfd import mission08, mission09, model08, score08
from benchmarks.tcfd.native08 import VIEWS

FORMAT = "tcfd10-dialogue-v1"


def _agents(out, model_path):
    from benchmarks.tcfd.agent10 import Agent10

    model = model08.load_model(model_path)
    if model is None:
        raise ValueError("a local GGUF is required")
    meter = mission09._Meter(model)
    agents = {}
    for view in VIEWS:
        root = out / view
        root.mkdir(mode=0o700)
        agents[view] = Agent10(meter, root, mode="tcfd10", view=view, seed=21, online=False)
    return agents, meter


def _sources(out):
    pins = mission09._snapshot(out)
    # With python -m this file runs as __main__, outside the package module list.
    here = Path(__file__)
    if here.name not in pins:
        content = here.read_bytes()
        (out / "source" / here.name).write_bytes(content)
        pins[here.name] = hashlib.sha256(content).hexdigest()
    return pins


def _order(minute):
    i = (minute - 1) % len(VIEWS)
    return VIEWS[i:] + VIEWS[:i]


def _slots(agents, meter, started, utc):
    for minute in range(1, max(mission09.HORIZONS) + 1):
        time.sleep(max(0, started + 60 * minute - time.monotonic()))
        elapsed, stamp = time.monotonic() - started, time.time()
        if not mission09._on_time(minute, elapsed, stamp - utc):
            yield dict(after=minute - 1, utc_s=stamp, elapsed_s=elapsed, reason="deadline")
            return
        task = mission08.question(minute)
        order = _order(minute)
        turns = {view: mission09._turn(agents[view], meter, task) for view in order}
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
    """Begin an independent, continuous 24 h run. No joining sessions or filling gaps."""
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
            current=mission09._current(),
        )
        mission08._write(log, header)
        mission08._publish(out, report)
        try:
            for row in _slots(agents, meter, started, utc):
                mission08._write(log, row)
                if "reason" in row:
                    report["gaps"].append(row)
                    # updated_utc_s belongs to the last fully observed prefix.
                    report["state"] = "interrupted"
                else:
                    mission09._record(report, row)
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
    """Check the published prefix without running a model or altering the log."""
    out = Path(out)
    check = mission09.verify(out)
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
        for minute in range(1, check["minutes"] + 1):
            row = json.loads(next(stream))
            if tuple(row["order"]) != _order(minute) or list(row["turns"]) != row["order"]:
                raise ValueError("unexpected policy order")
    return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify", action="store_true", help="Audit the published prefix only")
    args = parser.parse_args()
    result = verify(args.out) if args.verify else run(args.out, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
