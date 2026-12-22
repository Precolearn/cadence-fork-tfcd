"""One uninterrupted S1/S2 run. Diagnostic runs can never produce a physical pass."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .artifacts import BIN, DATA, SOURCES, digest, fixture, programs, write
from .energy import Limits, Reading, increment, integrate
from .hardware import _capture, _capture_diff
from .linux import SYS, Host, inspect
from .trace import ensure, worker_budget

RING = 4096
FRAME = struct.Struct("<21Q")
SIZE = 4096 + FRAME.size * RING
HEAD = struct.Struct("<4Q")
SAMPLE = struct.Struct("<3Q")
PERIOD = 1_000_000
FAILURES = (
    "OK",
    "DEADLINE",
    "DETACHED",
    "GATE",
    "EXPIRED",
    "ACTOR",
    "WORKER",
    "LATE_UPDATE",
    "OS",
    "ORDER",
)


def memory(pid: int) -> tuple[int, int]:
    def kb(path: str, key: str) -> int:
        with Path(f"/proc/{pid}/{path}").open("rt", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
        raise ValueError("missing " + key)

    return kb("smaps_rollup", "Rss"), kb("status", "VmLck")


def samples(path: Path) -> Iterator[Reading]:
    with path.open("rb") as f:
        while raw := f.read(SAMPLE.size):
            ensure(len(raw) == SAMPLE.size, "truncated meter log")
            yield Reading(*SAMPLE.unpack(raw))


def audit_tail(blob: bytes) -> dict[str, Any]:
    ensure(len(blob) == SIZE, "incorrect tail length")
    start, completed, finish, failed = HEAD.unpack_from(blob)
    ensure(failed < len(FAILURES) and completed <= 86_400_000, "invalid tail header")
    first = max(0, completed - RING)
    misses = 0
    previous = serial = 0
    for i in range(first, completed):
        row = FRAME.unpack_from(blob, 4096 + i % RING * FRAME.size)
        due, entered, issued = row[:3]
        ensure(due == start + i * PERIOD and due <= entered <= row[18] <= issued, "nonmonotonic tail")
        ensure(entered >= previous and (not finish or issued <= finish), "overlapping decisions")
        previous = issued
        ensure(row[9] <= 1 and row[10] < 8 and row[11] <= 2 and row[12] <= 18, "invalid state")
        ensure(0 < row[13] <= 80 and max(row[14:17]) <= 1 and row[17] <= 2, "invalid decision")
        margin, bound = struct.unpack("<dd", struct.pack("<QQ", *row[19:]))
        ensure(math.isfinite(margin) and 0 <= bound <= 1e-20, "bad motor solve")
        ensure(row[16] == (row[15] if row[17] else row[14]) == int(margin > 0), "inconsistent action")
        if row[5]:
            ensure(
                serial <= row[5] <= row[6] + 1 and row[6] < i and row[7] == start + row[6] * PERIOD,
                "bad source",
            )
            serial = row[5]
        if row[17] == 0:
            ensure(row[5] > 0 and row[6] < i and row[7] <= due, "bad snapshot")
        misses += int(issued - due > PERIOD)
    return dict(
        completed=completed,
        first=first,
        frames=completed - first,
        misses=misses,
        start_ns=start,
        finish_ns=finish,
        reason=FAILURES[failed],
    )


def qualify(stats: dict[str, Any], tail: dict[str, Any], count: int, profile: int) -> None:
    ensure(
        profile in (0, 1, 2)
        and (
            100 <= count <= 120000 if profile == 0 else count == (86400000 if profile == 1 else 28800000)
        ),
        "length",
    )
    ensure(stats["failure"] == 0 and tail["reason"] == "OK", "premature withdrawal")
    ensure(
        stats["completed"] == tail["completed"] == count and stats["feedback"] == count - 1, "incomplete"
    )
    ensure(
        stats["start_ns"] == tail["start_ns"] and stats["finish_ns"] == tail["finish_ns"], "trace clocks"
    )
    ensure(
        stats["start_ns"] > 0 and stats["finish_ns"] >= stats["start_ns"] + (count - 1) * PERIOD,
        "invalid clocks",
    )
    ensure(
        all(type(n) is int and n >= 0 for k, n in stats.items() if k not in ("core_us", "latency_us")),
        "invalid counter",
    )
    ensure(stats["awake"] + stats["calm"] + stats["rest"] == count, "invalid mode counts")
    ensure(stats["deadline_misses"] >= tail["misses"], "missing tail violations")
    ensure(
        stats["worst_tick"] < count
        and stats["max_latency_ns"] == stats["worst_dispatch_ns"] + stats["worst_compute_ns"],
        "worst tick",
    )
    ensure(
        stats["max_dispatch_ns"] >= stats["worst_dispatch_ns"]
        and stats["max_core_ns"] >= stats["worst_compute_ns"],
        "component maxima",
    )
    ensure(stats["dispatch_late"] + stats["late_in_core"] == stats["deadline_misses"], "miss accounting")
    for key in ("core_us", "latency_us"):
        bins = stats[key]
        ensure(
            len(bins) == 2001 and all(type(v) is int and v >= 0 for v in bins) and sum(bins) == count,
            "bad histogram",
        )
        maximum = min(2000, stats["max_" + key[:-2] + "ns"] // 1000)
        ensure(bins[maximum] > 0 and not any(bins[maximum + 1 :]), "histogram maximum")
    if not profile:
        return
    ensure(all(stats[k] > 0 for k in ("awake", "calm", "rest", "replayed")), "insufficient coverage")
    ensure(stats["consumer_peak"] <= RING and stats["max_latency_ns"] <= PERIOD, "lost or late")
    ensure(
        not any(
            stats[k] for k in ("faults", "deadline_misses", "expired_at_return", "aborted", "over_wall")
        ),
        "real-time violation",
    )
    elapsed = stats["finish_ns"] - stats["start_ns"]
    ensure((count - 1) * PERIOD <= elapsed <= count * PERIOD, "incorrect elapsed time")
    if profile == 2:
        ensure(_worker(stats)["load_qualified"], "S2 clock or load outside required bounds")


def _worker(stats: dict[str, Any]) -> dict[str, Any]:
    return worker_budget(
        stats["start_ns"], stats["finish_ns"], stats["s2_start_ns"], stats["s2_end_ns"], stats["s2_ns"]
    )


def observe(
    root: Path,
    host: Host,
    profile: int,
    n: int,
    founder: int,
    limits: Limits,
    temp: Path | None,
    report: dict[str, Any],
    fd: int,
) -> None:
    cmd = [
        str(BIN / "tfcd-soak"),
        str(DATA / "models.bin"),
        str(DATA / "inputs.bin"),
        *map(str, (host.main, host.background, profile, n, founder - 200, fd, os.getpid())),
    ]
    meter = host.energy if profile == 2 else None
    cpu_paths = [SYS / f"cpu{i}" / "cpufreq/scaling_cur_freq" for i in (host.main, host.background)]
    if profile == 2:
        ensure(
            meter is not None and temp is not None, "need temperature, frequency and cumulative energy"
        )
        for path in [*cpu_paths, temp]:
            if path is not None:
                int(path.read_text().strip())
    expires = time.monotonic_ns() + n * PERIOD + 15_000_000_000
    peak_rss = peak_lock = checks = 0
    last_sample = last_progress = 0
    last_seen = time.monotonic_ns()
    previous = None
    initial = None
    foot = root / "resource.jsonl"
    binary = root / "meter.bin"
    with (
        (root / "stats.json").open("xb") as out,
        (root / "native.log").open("xb") as err,
        foot.open("x") as resources,
        binary.open("xb") as power,
    ):
        job = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, pass_fds=(fd,))
        try:
            while job.poll() is None:
                now = time.monotonic_ns()
                epoch, done, finish, _ = HEAD.unpack(os.pread(fd, HEAD.size, 0))
                if done != last_progress:
                    last_seen = now
                    last_progress = done
                ensure(now < expires and now - last_seen < 10_000_000_000, "watchdog")
                if meter:
                    value = meter.poll()
                    if previous:
                        increment(previous, value, meter.modulus_uj, limits)
                    power.write(SAMPLE.pack(*value))
                    previous = value
                if epoch and not finish and (not initial or now - last_sample >= 1_000_000_000):
                    try:
                        rss, locked = memory(job.pid)
                    except (ProcessLookupError, FileNotFoundError):
                        if job.poll() is not None:
                            break
                        raise
                    if initial is None:
                        ensure(now < epoch, "missed initial resident watermark")
                        initial = rss, locked
                        report["initial_memory_bytes"] = [rss, locked]
                    last_sample = now
                    item = [now, done, rss, locked]
                    if profile == 2 and temp is not None:
                        temperature = int(temp.read_text().strip())
                        rates = [int(p.read_text().strip()) for p in cpu_paths]
                        ensure(-40000 <= temperature <= 200000 and min(rates) > 0, "thermal telemetry")
                        item.extend([temperature, *rates])
                    resources.write(json.dumps(item) + "\n")
                    resources.flush()
                    checks += 1
                    peak_rss = max(peak_rss, rss)
                    peak_lock = max(peak_lock, locked)
                    report.update(peak_bytes=[peak_rss, peak_lock], samples=checks)
                    if profile:
                        ensure(
                            locked == initial[1] > 0 and rss <= initial[0], "RSS grew or locking changed"
                        )
                time.sleep(0.02)
            if meter:
                # Poll across the boundary even if the meter reports with lag.
                while True:
                    value = meter.poll()
                    power.write(SAMPLE.pack(*value))
                    if value.before_ns - limits.lag_ns >= HEAD.unpack(os.pread(fd, HEAD.size, 0))[2]:
                        break
                    time.sleep(0.02)
        finally:
            if job.poll() is None:
                job.kill()
            report["exit_code"] = job.wait(timeout=5)
    ensure(job.returncode == 0, "native withdrawal, see tail.bin and native.log")
    ensure(
        initial is not None and (not profile or checks >= n // 1000 * 9 // 10), "incomplete monitoring"
    )
    stats = json.loads((root / "stats.json").read_bytes())
    report["worker"] = _worker(stats)
    report.update(metrics={k: v for k, v in stats.items() if not k.endswith("_us")})
    tail = audit_tail(os.pread(fd, SIZE, 0))
    qualify(stats, tail, n, profile)
    if meter:
        start, end = stats["start_ns"], stats["finish_ns"]
        interval = integrate(samples(binary), meter.modulus_uj, start, end, limits)
        report.update(
            energy=asdict(interval),
            joules_per_trigger=interval.joules(n),
            mean_watts=interval.watts(end - start),
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--diagnostic", type=int, metavar="TICKS")
    g.add_argument("--run", action="store_true", help="one 24 hour continuous qualification attempt")
    g.add_argument("--thermal", action="store_true", help="8 hours of continuous full S2 load")
    g.add_argument("--preflight", action="store_true")
    p.add_argument("--temperature", type=Path, help="CPU package hwmon temperature in millidegrees C")
    p.add_argument("--core", type=int, required=True)
    p.add_argument("--background", type=int, required=True)
    p.add_argument("--founder", type=int, default=200, choices=range(200, 220))
    p.add_argument("--external", type=Path)
    p.add_argument("--modulus-uj", type=int)
    p.add_argument("--max-watts", type=int, default=4096)
    p.add_argument("--lag-us", type=int, default=10000)
    p.add_argument("--quantum-uj", type=int, default=1000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.diagnostic is not None and not 100 <= args.diagnostic <= 120000:
        p.error("100 to 120000 ticks")
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    profile = 0 if args.diagnostic else 2 if args.thermal else 1
    n = args.diagnostic or (28800000 if args.thermal else 86400000)
    report: dict[str, Any] = dict(
        schema="soak.v1",
        profile=("diagnostic", "soak", "thermal")[profile],
        founder=args.founder,
        physical_authority=False,
        qualified=False,
        requested=n,
        status="WITHDRAWN",
        period_ns=PERIOD,
        tail_capacity=RING,
        tenfold_claim=False,
    )
    mask = os.sched_getaffinity(0)
    code = 1
    try:
        limits = Limits(args.max_watts, args.lag_us * 1000, args.quantum_uj)

        def probe() -> Host:
            return inspect(args.core, args.background, 90, limits, args.external, args.modulus_uj)

        host = probe()
        fixture()
        report.update(
            host=host.report,
            blockers=host.failures,
            source=SOURCES,
            binaries=programs(),
            meter_limits=asdict(limits),
            temperature_file=args.temperature,
        )
        if profile and host.failures:
            report["status"] = "BLOCKED"
            return 2
        if args.preflight:
            report["status"] = "READY_FOR_MEASUREMENT"
            return 0
        ensure(
            {args.core, args.background} <= mask and args.core != args.background,
            "two allowed CPUs needed",
        )
        if profile:
            os.sched_setaffinity(0, {host.monitor})
        before = _capture(host) if profile else None
        fd = os.memfd_create("tfcd-recent")
        try:
            os.ftruncate(fd, SIZE)
            observe(root, host, profile, n, args.founder, limits, args.temperature, report, fd)
        finally:
            try:
                blob = os.pread(fd, SIZE, 0)
                (root / "tail.bin").write_bytes(blob)
                report["tail"] = audit_tail(blob)
            finally:
                os.close(fd)
        if before:
            report["interrupts"] = _capture_diff(before, _capture(host), host)
            os.sched_setaffinity(0, mask)
            new = probe()
            ensure(not new.failures and host.report == new.report, "host changed")
        fixture()
        ensure(programs() == report["binaries"], "binary changed")
        report.update(status="PASS" if profile else "DIAGNOSTIC_ONLY", qualified=bool(profile))
        code = 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report["error"] = str(exc) or "interrupted"
    finally:
        os.sched_setaffinity(0, mask)
        report["hashes"] = {f.name: digest(f) for f in sorted(root.iterdir()) if f.is_file()}
        write(root / "receipt.json", report)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in ("status", "requested", "qualified", "error", "metrics")
                    if k in report
                }
            )
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
