"""Compare guest time with Windows arrival stamps, preserving every heartbeat."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import pace_clock
import season_raw
import season_run

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

BOUND = 250_000_000


def compare(data, beat):
    host = [r[0] for r in data]
    steps = [r[1] for r in data]
    guest = [r[2] for r in data]
    ensure(
        len(data) >= 2 and steps == list(range(beat, beat * (len(data) + 1), beat)), "missing heartbeat"
    )
    for stamps in (host, guest):
        ensure(all(type(x) is int and 0 < x < y for x, y in pairwise(stamps)), "clocks not increasing")
    wall = host[-1] - host[0]
    elapsed = guest[-1] - guest[0]
    delta = [(y[0] - x[0]) - (y[2] - x[2]) for x, y in pairwise(data)]
    ensure(sum(delta) == wall - elapsed, "drift does not sum")
    return dict(
        first=steps[0],
        last=steps[-1],
        host_ns=wall,
        guest_ns=elapsed,
        difference_ns=wall - elapsed,
        mean_hz=(steps[-1] - steps[0]) * 1e9 / wall,
        minimum_ns=min(delta),
        maximum_ns=max(delta),
        over=sum(abs(x) > BOUND for x in delta),
        within=abs(wall - elapsed) <= BOUND,
    )


def read(log, complete):
    rows, meta = pace_clock.stamps(log, complete=complete)
    if complete:
        ensure(rows[-1][1].startswith("complete "), "missing end marker")
        rows = rows[:-1]
    out = []
    for t, record in rows:
        if not complete and not record.startswith("beat "):
            break
        key, n, stamp, *rest = record.split()
        ensure(key == "beat" and len(rest) == 4, "unexpected clock record")
        out.append([t, int(n), int(stamp)])
    return out, meta


def measure(folder, report):
    path = folder / "clock-windows.log"
    data, meta = read(path, True)
    ensure(all(report["clock"][k] == v for k, v in meta.items()), "changed reference clock")
    mode = "raw" if report["contract"]["sources"] == season_raw.inputs() else "adjusted"
    row = dict(
        schema="tfcd.season.clock.v1",
        clock=mode,
        source=digest(path),
        series=data,
        span=compare(data, report["contract"]["config"]["beat"]),
    )
    audit(row, report)
    return row


def audit(row, report, folder=None):
    meta = report["clock"]
    contract = report["contract"]
    span = row["span"]
    data = row["series"]
    ensure(
        row["schema"] == "tfcd.season.clock.v1"
        and row["source"] == meta["host"]
        and row["clock"] in ("raw", "adjusted"),
        "changed clock",
    )
    ensure(
        contract["sources"] == (season_raw.inputs() if row["clock"] == "raw" else season_run.seal()),
        "wrong runner",
    )
    ensure(
        len(data) == meta["beats"]
        and data[-1][0] < meta["windows_ns"]
        and data[-1][2] < report["elapsed_ns"]
        and span == compare(data, contract["config"]["beat"])
        and span["last"] == report["samples"]
        and all(span[k] == meta[k] for k in ("minimum_ns", "maximum_ns")),
        "changed progress",
    )
    if folder is not None:
        ensure(measure(folder, report) == row, "changed arrival times")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--progress", action="store_true")
    args = p.parse_args()
    if args.progress:
        ticks, _ = read(args.folder / "clock-windows.log", False)
        print(compare(ticks, ticks[0][1]) if len(ticks) > 1 else "collecting")
    else:
        r = measure(args.folder, json.loads((args.folder / "report.json").read_bytes()))
        ensure(not args.output.exists(), "new path required")
        write(args.output, r)
        print(r["clock"], r["span"])
