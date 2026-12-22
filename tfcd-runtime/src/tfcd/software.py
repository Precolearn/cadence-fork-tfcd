"""Reproduce the 136,000-trigger software gate on two Linux CPUs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .artifacts import BIN, DATA, SOURCES, digest, fixture, programs, write
from .trace import Trace, ensure, rejections


def qualify(t: Trace, replay: dict[str, int]) -> dict[str, bool]:
    m = t.metrics
    summary = t.summary()
    ensure(m["groups"] == 20 and m["each"] == 6800, "full founder coverage required")
    ensure(m["period"] == 10000 and m["tau"] == 8000000, "unqualified sampling clock")
    ensure(m["worker"] == m["stress"] == 1 and not m["fault"], "unqualified load")
    ensure(not any(m[k] for k in ("fifo", "park", "pull", "skipped")), "unexpected scheduling")
    ensure(m["core"] == m["end_core"] != m["train_core"], "CPU placement")
    ensure(
        replay["frames"] == m["n"]
        and replay["feedback"] == m["updates"]
        and replay["versions"] == m["published"]
        and replay["mismatches"] == 0,
        "reexecution mismatch",
    )
    s = summary["snapshots"]
    return dict(
        p50=summary["core_ns"]["p50"] < 6000,
        p999=summary["core_ns"]["p999"] < 60000,
        hot_path=not any(summary["events"].values()),
        no_mixed=s["mixed"] == 0,
        no_starvation=s["missed_completed_before_entry"] == 0,
        safe=s["expired_at_return"] == 0,
        valid_cpu_clock=summary["s2"]["raw_recorded"] and summary["s2"]["cpu_clocks_consistent"],
        full_load=summary["s2"]["load_qualified"] and m["replayed"] > 0,
    )


def measure(path: Path, fg: int, bg: int, doc: dict[str, Any]) -> None:
    ensure(
        platform.system() == "Linux" and 0 <= fg < 1024 and 0 <= bg < 1024 and fg != bg,
        "two distinct Linux CPU IDs required",
    )
    ensure({fg, bg} <= os.sched_getaffinity(0), "unavailable CPU")
    _, _, targets = fixture()
    doc["binaries"] = programs()
    doc["settings"] = dict(
        foreground=fg,
        background=bg,
        period_ns=10000,
        tau_ns=8000000,
        kernel=platform.release(),
        arch=platform.machine(),
        sources=SOURCES,
    )
    common = [str(DATA / "models.bin"), str(DATA / "inputs.bin"), "20", "6800"]
    with (path / "native.log").open("xb") as log:
        subprocess.run(
            [str(BIN / "tfcd-probe"), *common, str(fg), str(bg), "1", "1", "0", "10000", "8000000", "0"],
            cwd=path,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    trace = Trace.read(path)
    doc["summary"] = trace.summary()
    doc["correct"] = int((trace.frames[:, 16].reshape(20, 10, 680) == targets[:, None, :]).sum())
    result = subprocess.run(
        [str(BIN / "tfcd-replay"), *common, "8000000", "1"],
        cwd=path,
        check=True,
        stdout=subprocess.PIPE,
        timeout=180,
    )
    replay = json.loads(result.stdout)
    doc["replay"] = replay
    doc["checks"] = qualify(trace, replay)
    doc["G3a"] = all(doc["checks"].values())
    doc["freshness_under_10ms"] = doc["summary"]["snapshots"]["age_ns"]["p999"] < 10_000_000
    doc["microsteps_under_2ms"] = trace.metrics["over_wall"] == 0
    doc["G3a_with_age"] = doc["G3a"] and doc["freshness_under_10ms"]
    if doc["G3a"]:
        doc["status"] = "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=int)
    parser.add_argument("--background", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = (args.output or Path("receipts") / f"sw-{time.time_ns()}").absolute()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    doc: dict[str, Any] = dict(
        schema="tfcd.sw.v2",
        status="FAILED",
        G3a=False,
        G3b=None,
        scope="Throughput and freshness. No hardware, deadline or energy claim.",
    )
    try:
        allowed = sorted(os.sched_getaffinity(0))
        ensure(len(allowed) >= 2, "two available Linux CPUs required")
        fg = args.core if args.core is not None else allowed[-2]
        bg = (
            args.background
            if args.background is not None
            else next(i for i in reversed(allowed) if i != fg)
        )
        measure(root, fg, bg, doc)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ArithmeticError,
        IndexError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        doc["failure"] = f"{type(exc).__name__} {exc}"
    doc["rejections"] = rejections(root / "native.log")
    doc["sha256"] = {p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()}
    write(root / "certificate.json", doc)
    print(
        json.dumps(
            dict(
                status=doc["status"],
                certificate=str(root / "certificate.json"),
                checks=doc.get("checks"),
                failure=doc.get("failure"),
            )
        )
    )
    return 0 if doc["G3a"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
