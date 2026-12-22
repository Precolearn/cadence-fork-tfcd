"""Conditional integer-distance proof for the optional early accept path."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest
from tfcd.trace import ensure


def verify():
    checks = [
        "example : (6 : Int)*36*2560*2560 < 2147483647 := by decide +kernel",
        "example : (36 : Int)*128*128 = 2*294912 := by decide +kernel",
        "example : (3 : Int)*2 > 5 := by decide +kernel",
    ]
    proof = check_lean(ROOT / "formal/Pulse.lean", checks, 4)
    ensure(
        set(proof["axioms"])
        == {"TFCD.pulse" + name for name in ("Coordinate", "Distance", "Skip", "Range")},
        "pulse proof changed",
    )
    return dict(
        **proof,
        schema="tfcd.pulse.lean.v1",
        native={
            file: digest(ROOT / "native" / file) for file in ("tfcd_pulse.h", "pulse.c", "pulse_audit.c")
        },
        assumptions="Squared distances of valid quantized signatures. The bound uses a lower bound on the distance to each other class. No claim about the C compiler, the sensor, timing or the truth of the recognized label.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify()
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(report, sort_keys=True, indent=2), file=f)
    else:
        ensure(
            json.loads((ROOT / "research/evidence/pulse-formal.json").read_bytes()) == report,
            "different pulse proof",
        )
    print("Lean pulse OK", len(report["axioms"]), report["exact_equalities_and_inequalities"])
