"""Fail-closed G3b validation on a dedicated PREEMPT_RT host. Never sends a bus command."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import BIN, DATA, SOURCES, digest, fixture, programs, write
from .energy import Interval, Limits, Reading, increment, integrate, ratio
from .linux import Activity, Host, inspect
from .trace import Trace, distribution, ensure, rejections

N = 136000


@dataclass(frozen=True, slots=True)
class Run:
    period: int
    deadline: int
    tau: int
    priority: int
    limits: Limits

    def __post_init__(self) -> None:
        ensure(100_000 <= self.deadline <= self.period <= 100_000_000, "deadline or period")
        ensure(2 * self.period < self.tau <= 10**9, "AoI limit cannot support two-step feedback")
        ensure(1 <= self.priority <= 90, "FIFO priority must be in 1..90")


def _pmu(value: int, enabled: int, running: int, error: int, duration: int) -> dict[str, int]:
    ensure(error == 0 and 0 < running == enabled and 0 < value < 2**64, "PMU unavailable or multiplexed")
    ensure(enabled >= duration * 0.98, "PMU did not cover the run")
    ensure(value <= 1000 * enabled < 2**64, "PMU rate or wrap")
    return dict(value=value, enabled_ns=enabled, running_ns=running)


def performance(t: Trace) -> dict[str, Any]:
    m = t.metrics
    elapsed = m["thread"]
    record: dict[str, Any] = {}
    for j, name in enumerate(("cycles", "instructions")):
        prefix = f"pmu{j}_"
        record[name] = _pmu(
            m[prefix + "value"],
            m[prefix + "enabled"],
            m[prefix + "running"],
            m[prefix + "errno"],
            elapsed,
        )
    if m["worker"]:
        values = list(struct.iter_unpack("<iiQQQ", (t.directory / "worker.pmu").read_bytes()))
        ensure(len(values) == 2, "PMU layout")
        for name, (_, err, val, en, run) in zip(("s2_cycles", "s2_instructions"), values, strict=True):
            record[name] = _pmu(val, en, run, err, m["bg_cpu"])
    return record


def validate(t: Trace, setup: Run, host: Host, busy: bool) -> dict[str, Any]:
    m, a = t.metrics, t.frames
    expected = {
        "core": host.main,
        "end_core": host.main,
        "train_core": host.background,
        "groups": 20,
        "each": 6800,
        "worker": int(busy),
        "stress": int(busy),
        "fault": 0,
        "fifo": setup.priority,
        "mlock_errno": 0,
        "scheduler": os.SCHED_FIFO,
        "period": setup.period,
        "deadline_ns": setup.deadline,
        "cpu_samples": 1,
        "pull": 0,
        "skipped": 0,
        "tau": setup.tau,
        "park": 1,
        "n": N,
    }
    for key, value in expected.items():
        ensure(m[key] == value, "unqualified setting " + key)
    summary = t.summary()
    core = a[:, 2] - a[:, 1]
    deadline = a[:, 2] - a[:, 0]
    summary["deadline_ns"] = setup.deadline
    summary["violations"] = int(np.sum(deadline > setup.deadline))
    summary["dispatch_late"] = int(np.sum(a[:, 1] - a[:, 0] > setup.deadline))
    summary["late_in_core"] = summary["violations"] - summary["dispatch_late"]
    summary["queue_wait_ns"] = m["schedule_wait_ns"]
    summary["pmu"] = performance(t)
    ensure(summary["violations"] == 0, "missed deadline")
    ensure(not any(summary["events"].values()), "hot-path heap, mutex or page fault")
    ensure(
        m["schedule_runs"] > 0 and m["schedule_runtime"] > 0 and m["schedule_wait_ns"] < 2**63,
        "invalid schedstat data",
    )
    ensure(distribution(core)["p50"] < 6000 and distribution(core)["p999"] < 60000, "G3a latency")
    if busy:
        ensure(
            summary["s2"]["raw_recorded"] and summary["s2"]["cpu_clocks_consistent"],
            "S2 thread CPU clock invalid",
        )
        ensure(summary["s2"]["adjusted_clock"]["load_qualified"], "S2 adjusted clock load inconsistent")
        ensure(m["replayed"] > 0 and summary["s2"]["load_qualified"], "S2 not under load")
        ensure(summary["snapshots"]["expired_at_return"] == 0, "unsafe snapshot use")
        ensure(
            summary["snapshots"]["cold"] <= N // 1000
            and summary["snapshots"]["age_ns"]["p999"] < setup.tau,
            "inadequate snapshot availability",
        )
        ensure(m["aborted"] == 0 and m["over_wall"] == 0, "S2 microstep overrun")
    return summary


def _capture(host: Host) -> dict[int, Activity]:
    return {cpu: Activity.read(cpu) for cpu in (host.main, host.background, *host.report["siblings"])}


def _capture_diff(
    old: dict[int, Activity], new: dict[int, Activity], host: Host
) -> dict[int, dict[str, Any]]:
    changes = {cpu: current.since(old[cpu]) for cpu, current in new.items()}
    for cpu, observation in changes.items():
        t = observation["ticks"]
        ensure(t["steal"] == 0, "CPU stolen by a hypervisor")
        if cpu in host.report["siblings"]:
            ensure(t["system"] + t["nice"] + t["user"] == 0, "SMT sibling was busy")
    return changes


def _diagnose_partial(loc: Path, setup: Run) -> None:
    failures = rejections(loc / "native.log")
    if failures:
        write(loc / "native-rejections.json", failures)
    partial = loc / "partial.bin"
    if not partial.is_file():
        return
    length = partial.stat().st_size
    ensure(0 < length <= N * 168 and length % 168 == 0, "invalid partial frame")
    rows = np.fromfile(partial, dtype="<i8").reshape(-1, 21)
    row = rows[-1]
    response = int(row[2] - row[0])
    dispatch = int(row[1] - row[0])
    ensure(0 <= dispatch <= response, "invalid failed trigger timing")
    text = (loc / "native.log").read_text(encoding="ascii", errors="replace")
    details = {k: int(v) for k, v in re.findall(r"([a-z_]+)=([0-9]+)", text)}
    write(
        loc / "withdrawal.json",
        dict(
            index=len(rows) - 1,
            frames=len(rows),
            frame_scope="last completed frame" if failures else "withdrawn frame",
            rejections=failures,
            deadline_ns=setup.deadline,
            response_ns=response,
            dispatch_ns=dispatch,
            core_ns=response - dispatch,
            deadline_missed=response > setup.deadline,
            late_before_entry=dispatch > setup.deadline,
            core_cpu_ns=int(row[4] - row[3]),
            local=bool(row[17]),
            snapshot_age_at_return_ns=int(row[2] - row[7]) if row[5] else None,
            native_diagnostic=details,
        ),
    )


def _monitor(
    cmd: list[str], loc: Path, host: Host, setup: Run
) -> tuple[list[Reading], dict[int, dict[str, Any]]]:
    meter = host.energy
    if meter is None or host.failures:
        raise ValueError("missing verified physical counter or host ineligible")
    history: list[Reading] = []

    def sample() -> None:
        point = meter.poll()
        if history:
            increment(history[-1], point, meter.modulus_uj, setup.limits)
        history.append(point)

    initial = _capture(host)
    start = time.monotonic_ns()
    sample()
    limit = start + N * setup.period + 60 * 10**9
    with (
        (loc / "native.log").open("xb") as log,
        subprocess.Popen(
            cmd,
            cwd=loc,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={"LANG": "C", "LC_ALL": "C", "PATH": "/usr/bin:/bin"},
        ) as proc,
    ):
        try:
            while True:
                try:
                    rc = proc.wait(timeout=0.020)
                    break
                except subprocess.TimeoutExpired:
                    sample()
                    ensure(time.monotonic_ns() < limit, "watchdog")
            until = time.monotonic_ns() + setup.limits.lag_ns
            sample()
            while history[-1].before_ns < until:
                time.sleep(min(0.02, setup.limits.lag_ns / 1e9))
                sample()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            write(loc / "energy.json", history)
            final = _capture(host)
            write(
                loc / "interrupts.json",
                {
                    "initial": {k: asdict(v) for k, v in initial.items()},
                    "final": {k: asdict(v) for k, v in final.items()},
                },
            )
    _diagnose_partial(loc, setup)
    changes = _capture_diff(initial, final, host)
    write(loc / "irq-delta.json", changes)
    ensure(rc == 0, f"native measurement stopped with status {rc}, see {loc.name}/native.log")
    return history, changes


def _run(root: Path, label: str, setup: Run, host: Host, busy: bool) -> Interval:
    loc = root / label
    loc.mkdir(mode=0o700)
    model = DATA / "models.bin"
    samples = DATA / "inputs.bin"
    cmd = [
        str(BIN / "tfcd-probe"),
        str(model),
        str(samples),
        *map(
            str,
            (
                20,
                6800,
                host.main,
                host.background,
                int(busy),
                int(busy),
                0,
                setup.period,
                setup.tau,
                setup.priority,
                20000,
                0,
                setup.deadline,
            ),
        ),
    ]
    history, interrupts = _monitor(cmd, loc, host, setup)
    trace = Trace.read(loc)
    write(loc / "timing.json", trace.summary())
    summary = validate(trace, setup, host, busy)
    meter = host.energy
    if meter is None:
        raise ValueError("counter disappeared")
    interval = integrate(
        history, meter.modulus_uj, int(trace.frames[0, 0]), int(trace.frames[-1, 2]), setup.limits
    )
    duration = int(trace.frames[-1, 2]) - int(trace.frames[0, 0])
    summary.update(
        irq=interrupts,
        energy=asdict(interval),
        joules_per_trigger=interval.joules(N),
        measured_duration_ns=duration,
        mean_watts=interval.watts(duration),
    )
    result = subprocess.run(
        [
            str(BIN / "tfcd-replay"),
            str(model),
            str(samples),
            "20",
            "6800",
            str(setup.tau),
            str(int(busy)),
        ],
        check=True,
        cwd=loc,
        timeout=120 + N * setup.period / 5e8,
        stdout=subprocess.PIPE,
        text=True,
    )
    replay = json.loads(result.stdout)
    ensure(
        replay["frames"] == N
        and replay["feedback"] == trace.metrics["updates"]
        and replay["versions"] == trace.metrics["published"]
        and replay["mismatches"] == 0,
        "incomplete audit",
    )
    summary["replay"] = replay
    write(loc / "receipt.json", summary)
    return interval


def _verdict(setup: Run, windows: dict[bool, list[Interval]]) -> dict[str, Any]:
    """Only called after every window, PMU, replay, host and build check succeeded."""
    calm, full = windows[False], windows[True]
    r, tenfold = ratio(calm, full)
    positive = min(i.lower_uj for i in full) > max(i.upper_uj for i in calm)
    canonical = (len(full), setup.period, setup.deadline, setup.tau, setup.priority) == (
        2,
        1_000_000,
        1_000_000,
        8_000_000,
        90,
    )
    return dict(
        conservative_ratio=r,
        deadline_passed=True,
        energy_passed=tenfold,
        positive_saving=positive,
        G3b=canonical,
        profile_04=canonical,
        status="PASS_TIMING" if canonical else "DIAGNOSTIC_ONLY",
        energy_status="ENERGY_UNVERIFIED"
        if not positive
        else "TENFOLD_CLAIM_UNMET"
        if not tenfold
        else "EQUIVALENT_BASELINE_REQUIRED",
        # FULL is forced rehearsal. It does not establish equivalent task performance.
        tenfold_claim=False,
    )


def _measure(path: Path, args: argparse.Namespace, receipt: dict[str, Any]) -> int:
    limits = Limits(args.max_watts, args.lag_us * 1000, args.quantum_uj)
    period = args.period_us * 1000
    tau = max(8_000_000, 3 * period) if args.max_age_us is None else args.max_age_us * 1000
    deadline = period if args.deadline_us is None else args.deadline_us * 1000
    setup = Run(period, deadline, tau, args.priority, limits)
    host = inspect(args.core, args.background, args.priority, limits, args.external, args.modulus_uj)
    receipt.update(host=host.report, settings=asdict(setup), blockers=host.failures)
    fixture()
    identity = programs()
    receipt.update(fixtures=SOURCES, binaries=identity)
    if host.failures:
        receipt["status"] = "BLOCKED"
        return 2
    if not args.run:
        receipt["status"] = "READY_FOR_MEASUREMENT"
        return 0
    order = [False, True, True, False] if args.pairs == 2 else [False, True]
    receipt["windows"] = []
    windows: dict[bool, list[Interval]] = {True: [], False: []}
    mask = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {host.monitor})
        for k, busy in enumerate(order):
            label = f"{k + 1:02d}-" + ("full" if busy else "calm")
            print("measuring", label, flush=True)
            bound = _run(path, label, setup, host, busy)
            windows[busy].append(bound)
            receipt["windows"].append(label)
    finally:
        os.sched_setaffinity(0, mask)
    # Reject hotplug, replacement of a counter and any changes to inputs or software.
    after = inspect(args.core, args.background, args.priority, limits, args.external, args.modulus_uj)
    ensure(not after.failures and after.report == host.report, "host changed during validation")
    ensure(programs() == identity, "build changed")
    fixture()
    receipt.update(_verdict(setup, windows))
    return 0


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute paired physical measurements")
    mode.add_argument("--preflight", action="store_true", help="inspect this machine only (default)")
    parser.add_argument("--output", type=Path, help="new output directory, never overwritten")
    parser.add_argument("--core", type=int, help="isolated foreground CPU number")
    parser.add_argument("--background", type=int, help="isolated S2 CPU on a different physical core")
    parser.add_argument("--priority", type=int, default=80, help="foreground SCHED_FIFO priority")
    parser.add_argument("--period-us", type=int, default=1000)
    parser.add_argument("--deadline-us", type=int, help="defaults to the period")
    parser.add_argument("--max-age-us", type=int, help="defaults to max(8000, 3 periods)")
    parser.add_argument("--pairs", type=int, choices=[1, 2], default=2, help="2 pairs use ABBA order")
    parser.add_argument("--external", type=Path, help="external cumulative hwmon energyN_input")
    parser.add_argument("--modulus-uj", type=int, help="external wrap modulus")
    parser.add_argument("--max-watts", type=int, default=4096, help="assumed physical upper bound")
    parser.add_argument("--lag-us", type=int, default=10000, help="meter reporting lag bound")
    parser.add_argument("--quantum-uj", type=int, default=1000, help="meter rounding error bound")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = arguments().parse_args(argv)
    path = (args.output or Path("receipts") / f"hw-{time.time_ns()}").absolute()
    try:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Cannot create a fresh receipt directory. {exc}", file=sys.stderr)
        return 2
    receipt: dict[str, Any] = dict(
        schema="tfcd.hw.v2",
        mode="run" if args.run else "preflight",
        status="FAILED",
        G3b=False,
        deadline_passed=None,
        energy_passed=None,
        positive_saving=None,
        energy_status="UNMEASURED",
        tenfold_claim=False,
        conservative_ratio=None,
        assumptions=[
            "Dedicated cores and a physical Linux host",
            "No energy resets, bounded reporting lag, quantum and maximum package power",
        ],
        scope="Absolute release to in-memory command commit. No external device, transport or actuator.",
        trigger_count_per_run=N,
        started_unix_ns=time.time_ns(),
    )
    rc = 2
    try:
        rc = _measure(path, args, receipt)
    except (
        ValueError,
        OSError,
        RuntimeError,
        OverflowError,
        KeyError,
        IndexError,
        TypeError,
        struct.error,
        subprocess.SubprocessError,
        ArithmeticError,
        KeyboardInterrupt,
    ) as exc:
        receipt["failure"] = f"{type(exc).__name__} {exc}"
    finally:
        receipt["finished_unix_ns"] = time.time_ns()
        receipt["sha256"] = {
            str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()
        }
        write(path / "certificate.json", receipt)
    print(
        json.dumps(
            {
                "certificate": str(path / "certificate.json"),
                "status": receipt["status"],
                "blockers": receipt.get("blockers", []),
                "failure": receipt.get("failure"),
                "G3b": receipt["G3b"],
                "energy_status": receipt["energy_status"],
                "ratio": receipt["conservative_ratio"],
            },
            ensure_ascii=False,
        )
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
