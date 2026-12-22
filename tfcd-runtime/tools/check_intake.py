"""Check input queue bounds, recoverable prefixes, and concrete seconds with Lean's kernel."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.intake import LIMIT, Sensor
from tfcd.trace import ensure


def summaries():
    sensor = Sensor(-1)
    items = []
    stamp = 0
    for k in (0, 3, 6, 7, 4, 2, 1, 5, 0, 1):
        if len(items) == 5:
            stamp += 10**9
        for i in range(25):

            def sample(mask, i=i, k=k):
                return [(8 if i % 2 else -8) if k & mask else 0, 0, 9]

            row = dict(at_ns=stamp, torso=sample(1), arm=sample(2), leg=sample(4))
            s = sensor.accept(json.dumps(row).encode())
            if i < 24:
                ensure(s is None, "early confirmation")
            stamp += 40000000
        ensure(
            s is not None
            and s.activity == k
            and s.segment == (len(items) in (0, 5))
            and not s.discarded
            and s.number == 25 * (len(items) + 1),
            "wrong complete second",
        )
        items.append(s.activity + 8 * int(s.segment))
    return items


def fold(items):
    result = 0
    for item in items:
        result = result * 17 + item + 1
    return result


def verify():
    ensure(LIMIT == 4, "changed queue capacity")
    tape = summaries()
    checks = []
    step = "(fun (v a : Nat) => v*17+a+1)"
    for n in range(len(tape) + 1):
        for told in range(max(0, n - LIMIT), n + 1):
            for persisted in range(told, min(n, told + 1) + 1):
                disk = fold(tape[:persisted])
                group = f"(TFCD.Lane.mk {tape[:n]} {persisted} {told} {disk})"
                checks.append(
                    f"example : TFCD.laneCorrect {step} 0 {group} := by unfold TFCD.laneCorrect; decide +kernel"
                )
                checks.append(
                    f"example : ((({tape} : List Nat).drop {told}).drop {persisted - told}).foldl {step} {disk} = {fold(tape)} := by decide +kernel"
                )
    proof = check_lean(ROOT / "formal/Intake.lean", checks, 4)
    ensure(
        set(proof["axioms"])
        == {"TFCD.intakePrefix", "TFCD.intakeBound", "TFCD.intakeResume", "TFCD.intakeRetained"},
        "proof count",
    )
    return dict(
        **proof,
        schema="tfcd.intake.proof.v1",
        cases=len(checks),
        seconds=tape,
        algorithm=digest(ROOT / "src/tfcd/intake.py"),
        scope="Ordered complete summaries, single pending replacement, deterministic exact step, recoverable persisted prefix and retained raw input from last durable acknowledgment. Does not prove physical durability, timing, Python scheduling, sensor validity or equivalence of implementations.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/intake-formal.json").read_bytes())
        ensure(all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof")
    print(report["lean"], report["cases"], list(report["axioms"]))
