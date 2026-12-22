"""Conditional fixed-priority response bound. Cannot measure, tune or approve its own inputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from tfcd.artifacts import digest
from tfcd.trace import Trace, ensure

BASE = Path(__file__).resolve().parent / "rta"
REV = "8bb83ad7699e95a092bb6ed86f3b094ffab40cee"
ABBA = ["01-calm", "02-full", "03-full", "04-calm"]


def natural(n, lo=1):
    ensure(type(n) is int and lo <= n <= 10**12, "invalid integer input")
    return n


def upper(ns, permille, *, zero=False):
    # Round costs and jitter UP, with integer arithmetic and no binary floating point.
    return (natural(ns, 0 if zero else 1) * natural(permille, 1000) + 999999) // 1000000


def measured_core(path):
    doc = json.loads(path.read_bytes())
    ensure(
        doc["schema"] == "tfcd.hw.v2"
        and doc["G3b"] is True
        and doc["mode"] == "run"
        and doc["windows"] == ABBA
        and doc["deadline_passed"] is True,
        "missing G3b ABBA evidence",
    )
    settings = doc["settings"]
    ensure(
        (settings["period"], settings["deadline"], settings["priority"], settings["tau"])
        == (1000000, 1000000, 90, 8000000),
        "noncanonical clock or priority",
    )
    for name, h in doc["sha256"].items():
        item = (path.parent / name).resolve(strict=True)
        ensure(item.is_relative_to(path.parent) and digest(item) == h, "changed hardware artifact")
    maxima = []
    for tag in ABBA:
        loc = path.parent / tag
        ensure(
            all(str(p.relative_to(path.parent)) in doc["sha256"] for p in loc.iterdir() if p.is_file()),
            "untracked hardware window",
        )
        result = json.loads((loc / "receipt.json").read_bytes())
        t = Trace.read(loc)
        values = t.summary()
        ensure(
            values["count"] == 136000
            and result["replay"]["mismatches"] == 0
            and not values["late"]
            and values["core_ns"] == result["core_ns"],
            "invalid timing or replay",
        )
        maxima.append(natural(values["core_ns"]["max"]))
    return max(maxima)


def solve(source, out):
    data = json.loads(source.read_bytes())
    ensure(data["schema"] == "tfcd.rta.v1", "input schema")
    bounds = {}
    for name in ("core", "release", "irq", "bus"):
        term = data[name]
        path = (source.parent / term["file"]).resolve(strict=True)
        ensure(path.is_file() and digest(path) == term["sha256"], "missing or changed " + name)
        ensure(isinstance(term["basis"], str) and term["basis"].strip(), "source description")
        raw = measured_core(path) if name == "core" else natural(term["ns"])
        if name == "release":
            ensure(natural(term["duration_s"]) >= 86400 and raw <= 200000, "incomplete or late timerlat")
        bounds[name] = upper(raw, term["safety_permille"])
        out["sources"][name] = {**term, "ns": raw, "upper_us": bounds[name]}
    # IRQ arrival lower bound rounds DOWN. It must cover the aggregate interrupt stream.
    irq = data["irq"]
    gap = natural(irq["min_gap_ns"]) // 1000
    ensure(gap > 0, "IRQ arrival gap below solver resolution")
    jitter = upper(irq["jitter_ns"], irq["safety_permille"], zero=True)
    ensure(data["bus"]["per_job_total"] is True and irq["aggregate"] is True, "not a per-job envelope")
    args = [bounds[k] for k in ("core", "release", "irq", "bus")] + [gap, jitter]
    out.update(costs_us=args)
    path = BASE / "target/release/tfcd-rta"
    env = dict(os.environ, CARGO_TARGET_DIR=str(BASE / "target"))
    subprocess.run(
        ["cargo", "build", "--locked", "--offline", "--release"], cwd=BASE, env=env, check=True
    )
    out["solver_sha256"] = digest(path)
    result = subprocess.run([str(path), *map(str, args)], text=True, capture_output=True, timeout=20)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "solver failure")
    irq_bound, r = map(int, result.stdout.split())
    ensure(irq_bound <= gap and r <= 1000, "deadline exceeded")
    out.update(status="CONDITIONAL_BOUND", irq_response_us=irq_bound, response_us=r, refusal=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = dict(
        status="BLOCKED",
        solver_revision=REV,
        refusal=1,
        deadline_us=1000,
        response_us=None,
        sources={},
        measurement_assisted=True,
        static_wcet=False,
        assumptions=[
            "One fixed-priority core with an aggregate higher-priority IRQ stream",
            "Each job is charged the entire bounded bus, DMA and cache interference cost",
            "Measured envelopes, jitter and minimum separations remain valid under deployment load",
        ],
    )
    try:
        ensure(a.input is not None, "supply ABBA, timerlat, aggregate IRQ and bus evidence")
        solve(a.input, out)
    except (TypeError, ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        out.update(reason=str(exc))
    with a.output.open("x") as f:
        json.dump(out, f, sort_keys=True, indent=2, ensure_ascii=False)
        f.write("\n")
    print(out["status"], out.get("reason", out.get("response_us")))
    return 2 if out["refusal"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
