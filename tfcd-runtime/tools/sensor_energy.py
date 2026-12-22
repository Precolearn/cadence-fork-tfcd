"""Standalone ABBA energy comparison on 7,369 identical full sensor windows.

Counts agree across windows. No conclusion about an entire AI, its acquisition
hardware or a fixed-period controller can be inferred from batch processing.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import pocket_eval as pocket

from tfcd import linux
from tfcd.activity import WindowReader, read_weights
from tfcd.artifacts import digest, programs, write
from tfcd.energy import Limits, Reading, integrate, ratio
from tfcd.trace import ensure

FINGERPRINT = "1d9109654dec25a690b47192a353d22eb4467b91d1107755bf81243dec88bed6"
ORDER = ["numpy", "native", "native", "numpy"]
N = 7369
REPEATS = 8


def inputs(path):
    ensure(path is not None and digest(path) == pocket.SHA, "use MotionSense B_Accelerometer_data.zip")
    with ZipFile(path) as z:
        rows = [
            x
            for (who, _, _), name in pocket.files(z).items()
            if who >= 17
            for x in pocket.windows(pocket.accel(z, name))
        ]
    ensure(len(rows) == N, "test split changed")
    return rows


def preflight(args, limits):
    allowed = os.sched_getaffinity(0)
    issues = []
    if args.core not in allowed:
        issues.append("core not available")
    if linux._virtual() or "microsoft" in platform.release().lower():
        issues.append("physical host required")
    if "idle=poll" in linux._read("/proc/cmdline").split():
        issues.append("polling idle policy")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1" or os.environ.get("OMP_NUM_THREADS") != "1":
        issues.append("single thread BLAS and OMP required")
    meter = None
    try:
        pkg = int(linux._topology(args.core, "physical_package_id"))
        ensure(pkg >= 0, "missing package id")
        meter = linux.meter(pkg, args.external, args.modulus_uj)
        ensure(limits.upper(100_000_000) < meter.modulus_uj, "insufficient counter range")
        meter.poll()
    except (OSError, ValueError) as err:
        issues.append(str(err))
        meter = None
    return meter, issues


def trial(rows, name, meter, limits):
    reader = WindowReader(read_weights("pocket"), native=name == "native")
    for x in rows[:128]:
        reader.classify(x)
    # The comparison includes identical in-band meter polling at a fixed count.
    raw = [meter.poll()]
    out = bytearray(3 * N * REPEATS)
    start = time.monotonic_ns()
    i = 0
    for _ in range(REPEATS):
        for j, x in enumerate(rows):
            out[i] = reader.classify(x)
            out[i + 1] = out[i + 2] = 1
            i += 3
            if j % 64 == 63:
                raw.append(meter.poll())
    end = time.monotonic_ns()
    raw.append(meter.poll())
    while raw[-1].before_ns < end + limits.lag_ns:
        time.sleep(0.01)
        raw.append(meter.poll())
    hashes = [hashlib.sha256(out[i : i + 3 * N]).hexdigest() for i in range(0, len(out), 3 * N)]
    return dict(engine=name, start=start, end=end, predictions=hashes, readings=raw)


def audit(doc):
    ensure(
        doc["schema"] == "tfcd.sensor_energy.v1" and doc["archive"] == pocket.SHA and not doc["blockers"],
        "blocked or wrong report",
    )
    limits = Limits(**doc["limits"])
    modulus = doc["meter"]["modulus_uj"]
    groups = {"native": [], "numpy": []}
    prev = 0
    details = []
    for expected, trace in zip(ORDER, doc["windows"], strict=True):
        ensure(
            trace["engine"] == expected and trace["predictions"] == [FINGERPRINT] * REPEATS,
            "unmatched work or results",
        )
        raw = [Reading(*v) for v in trace["readings"]]
        ensure(len(raw) >= REPEATS * (N // 64) + 2 and raw[0].before_ns > prev, "meter sequence")
        ensure(all(type(n) is int for r in raw for n in r), "noninteger counter")
        prev = raw[-1].after_ns
        cost = integrate(raw, modulus, trace["start"], trace["end"], limits)
        groups[expected].append(cost)
        details.append(
            dict(
                engine=expected,
                energy=asdict(cost),
                joules_per_window=cost.joules(N * REPEATS),
                mean_watts=cost.watts(trace["end"] - trace["start"]),
            )
        )
    value, above = ratio(groups["native"], groups["numpy"])
    return dict(
        triggers=N * REPEATS,
        windows=details,
        conservative_ratio=value,
        numeric_tenfold=above,
        positive_saving=min(c.lower_uj for c in groups["numpy"])
        > max(c.upper_uj for c in groups["native"]),
        claim_scope="same full sensor labels, preloaded batch only",
        system_tenfold_claim=False,
        G3b=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", type=Path, metavar="MOTION_ZIP")
    mode.add_argument("--replay", type=Path, metavar="RECEIPT")
    p.add_argument("--output", type=Path)
    p.add_argument("--core", type=int, default=2)
    p.add_argument("--external", type=Path)
    p.add_argument("--modulus-uj", type=int)
    p.add_argument("--max-watts", type=int, default=4096)
    p.add_argument("--lag-us", type=int, default=10000)
    p.add_argument("--quantum-uj", type=int, default=1000)
    args = p.parse_args()
    if args.replay:
        doc = json.loads(args.replay.read_bytes())
        ensure(
            doc["status"] == "MEASURED" and json.loads(json.dumps(audit(doc))) == doc["result"],
            "receipt mismatch",
        )
        print(json.dumps(doc["result"], sort_keys=True))
        return 0
    if not args.output or args.output.exists():
        p.error("a new --output file is required")
    limits = Limits(args.max_watts, args.lag_us * 1000, args.quantum_uj)
    counter, issues = preflight(args, limits)
    doc = dict(
        schema="tfcd.sensor_energy.v1",
        core=args.core,
        host=platform.release(),
        meter=asdict(counter) if counter else None,
        limits=asdict(limits),
        blockers=issues,
        archive=pocket.SHA,
        status="BLOCKED" if issues else "READY_FOR_MEASUREMENT",
        result=None,
        windows=[],
        binaries=programs(),
    )
    if args.run and not issues:
        try:
            identity = linux._identity(counter)
            os.sched_setaffinity(0, {args.core})
            rows = inputs(args.run)
            for engine in ORDER:
                doc["windows"].append(trial(rows, engine, counter, limits))
                ensure(
                    linux._identity(counter) == identity and os.sched_getaffinity(0) == {args.core},
                    "meter or placement changed",
                )
            ensure(programs() == doc["binaries"], "changed binaries")
            doc.update(status="MEASURED", result=audit(doc))
        except (OSError, ValueError, RuntimeError) as err:
            doc.update(status="FAILED", reason=str(err))
    write(args.output, doc)
    print(doc["status"], issues, doc.get("reason", ""), doc["result"])
    return 0 if doc["status"] in ("MEASURED", "READY_FOR_MEASUREMENT") else 2


if __name__ == "__main__":
    raise SystemExit(main())
