"""Reconcile staged diagnostic heartbeats with Windows performance counter timestamps."""

import argparse
import json
from pathlib import Path

import pace_clock
import staged_eval as trial

from tfcd.artifacts import digest
from tfcd.trace import ensure


def check(report, clock):
    n = [trial.PILOT_N] * 3 if report["pilot"] else trial.SAMPLES
    expected = sum((x + 1499) // 1500 for x in n)
    rows = report["rows"]
    ensure(
        clock["schema"] == "tfcd.staged.clock.v1"
        and clock["beats"] == expected
        and clock["span_ns"] == rows[-1]["start_ns"] + rows[-1]["elapsed_ns"] - rows[0]["start_ns"]
        and clock["windows_ns"] == clock["overhead_ns"] + clock["span_ns"]
        and clock["minimum_ns"] <= clock["maximum_ns"]
        and clock["frequency"] > 0
        and abs(clock["windows_utc_ns"] - clock["windows_ns"]) <= clock["calendar_max_abs_delta_ns"]
        and clock["max_abs_ns"] == max(abs(clock["minimum_ns"]), abs(clock["maximum_ns"])),
        "clock accounting",
    )


def examine(folder, report):
    host = folder / "clock-windows.log"
    guest = folder / "stages.log"
    records, meta = pace_clock.stamps(host)
    ensure([s for _, s in records] == guest.read_text("utf-8").splitlines(), "output differs")
    totals = [trial.PILOT_N] * 3 if report["pilot"] else trial.SAMPLES
    period = report["period_ns"]
    offset = 0
    delta = []
    beats = 0
    for mode, n, row in zip(trial.PHASES, totals, report["rows"], strict=True):
        prev_time = prev_elapsed = 0
        for done in [*range(1500, n, 1500), n]:
            t, s = records[offset]
            tag, key, value, count, elapsed = s.split()
            elapsed = int(elapsed)
            ensure(
                tag == "beat"
                and mode == key
                and int(value) == done
                and int(count) == n
                and max(prev_elapsed, (done - 1) * period) <= elapsed <= row["elapsed_ns"],
                "unexpected progress",
            )
            if prev_elapsed:
                delta.append((t - prev_time) - (elapsed - prev_elapsed))
            prev_time, prev_elapsed = t, elapsed
            beats += 1
            offset += 1
        summary = json.dumps(row["metrics"]["stages"]["finish"], sort_keys=True)
        ensure(records[offset][1] == f"checked {mode} {summary}", "stage receipt")
        offset += 1
    ensure(len(records) == offset, "extra console output")
    rows = report["rows"]
    span = rows[-1]["start_ns"] + rows[-1]["elapsed_ns"] - rows[0]["start_ns"]
    doc = dict(
        schema="tfcd.staged.clock.v1",
        **meta,
        host=digest(host),
        log=digest(guest),
        beats=beats,
        minimum_ns=min(delta),
        maximum_ns=max(delta),
        max_abs_ns=max(map(abs, delta)),
        span_ns=span,
        overhead_ns=meta["windows_ns"] - span,
    )
    check(report, doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    study = json.loads((args.folder / "report.json").read_bytes())
    summary = examine(args.folder, study)
    trial.pace.encode_file(args.output, summary)
    print(summary)
