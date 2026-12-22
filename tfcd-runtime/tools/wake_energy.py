"""Paired package meter for two blocking S2 schedules. The host only receives scores and timing."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import host_energy as host
import paired_meter as paired
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
MODES = {"fast": ("every", "six"), "slow": ("every", "block")}
N = 13600


def setup(mode):
    files = (
        "research/WAKE_PROTOCOL.md",
        "tools/wake_energy.py",
        "tools/wake_eval.py",
        "tools/wake_trials.py",
        "tools/age_trials.py",
        "tools/age_eval.py",
        "tools/host_trial.py",
        "native/wake.c",
        "native/tfcd.h",
        "native/src/actor.rs",
        "native/src/abi.rs",
        "native/src/sleep.rs",
        "native/src/exchange.rs",
        "src/tfcd/data/models.bin",
        "src/tfcd/data/inputs.bin",
    )
    return dict(
        task="tfcd.wake.energy.v1",
        mode=mode,
        clock="CLOCK_MONOTONIC_RAW",
        cores=[2, 4],
        period=1_000_000 if mode == "fast" else 5_000_000,
        count=N,
        sources={k: host.sha(ROOT / k) for k in files},
    )


def audit(doc, report=None):
    mode = doc["mode"]
    contract = setup(mode)

    def validate(kind, result, elapsed):
        meta = result["meta"]
        row = result["score"]
        dt = meta["end"] - meta["start"]
        p = meta["account"]
        check(
            row["count"] == result["count"] == N
            and kind == meta["rule"]
            and meta["period"] == contract["period"]
            and N * contract["period"] <= p["elapsed"] < dt <= elapsed,
            "wrong run",
        )
        check(
            row["local"] == row["local_ok"]
            and (row["used_ns"]["peak"] or 0) <= 8_000_000
            and p["last"] == row["queue"]["service_ns"]["n"] == N - 20
            and row["late_entry"] <= row["late"] <= row["late_including_signal"]
            and 0 <= row["correct"] <= N,
            "wrong service",
        )
        check(all(0 < p[k] <= elapsed + 20_000_000 for k in ("s1_cpu", "s2_cpu")), "CPU clocks")
        if mode == "slow":
            check(row["local"] == N and row["different"] == 0, "different slow actions")

    if report is not None:
        check(
            report["trace"]["group"] == mode and report["trace"]["cores"] == contract["cores"],
            "wrong group",
        )
        for item, meta, row in zip(doc["windows"], report["trace"]["runs"], report["rows"], strict=True):
            check(item["result"]["score"] == row and item["result"]["meta"] == meta, "different archive")
    return paired.analyse(doc, contract, MODES[mode], validate)


def worker(out, mode):
    import host_trial as trial
    import wake_eval
    import wake_trials as w

    from tfcd.artifacts import write

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    arrays = w.read_source(mode)
    contract = setup(mode)
    cores = tuple(contract["cores"])
    check(w.order(mode) == paired.sequence(*MODES[mode]), "wrong order")
    with tempfile.TemporaryDirectory() as d:
        lib, binary = w.build(Path(d))
        trace = w.layout(mode, cores, arrays, binary)
        write(out / "setup.json", trace)
        print(json.dumps(contract), flush=True)
        first = None
        for i, rule in enumerate(w.order(mode)):
            tick = w.period(mode, rule)
            current = w.Window(lib, arrays, cores)
            clocks = trial.boundary(i, rule)
            cpu = time.process_time_ns()
            current.run(rule, tick)
            effort = time.process_time_ns() - cpu
            trial.stop(clocks)
            meta = current.save(out, i)
            trace["runs"].append(meta)
            score = wake_eval.score(current.rows, current.work, meta, arrays, first)
            if first is None:
                first = current.rows["issued"].copy()
            result = dict(count=score["count"], cpu_ns=effort, meta=meta, score=score)
            print(json.dumps(result, separators=(",", ":"), allow_nan=False), flush=True)
        check(
            contract == setup(mode)
            and trace["source"] == w.source()
            and w.inputs(arrays, mode) == trace["input"],
            "changed metering inputs",
        )
        write(out / "trace.json", trace)
        wake_eval.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="op", required=True)
    c = sub.add_parser("worker")
    c.add_argument("archive", type=Path)
    c.add_argument("mode", choices=MODES)
    c = sub.add_parser("measure")
    c.add_argument("mode", choices=MODES)
    c.add_argument("output", type=Path)
    c.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.op == "worker":
        worker(args.archive, args.mode)
    else:
        paired.collect(args.output, args.mode, args.command, setup(args.mode), MODES[args.mode], audit)
