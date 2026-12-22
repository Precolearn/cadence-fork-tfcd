"""Exact retained-witness and foreign-pair scheduling lemmas."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest
from tfcd.trace import ensure


def verify():
    checks = [
        "example : TFCD.separation 2147483647 [] = 2147483647 := by decide +kernel",
        "example : TFCD.separation 2147483647 [49,16,16,100] = 16 := by decide +kernel",
        "example : TFCD.separation 16 [0,3] = 0 := by decide +kernel",
        "example : (24 : Nat)*40 < 32767 := by decide +kernel",
        "example : (960:Nat)*959/2 < 4294967295 := by decide +kernel",
    ]
    result = check_lean(ROOT / "formal/Delta.lean", checks, 3)
    ensure(
        set(result["axioms"]) == {"TFCD.deltaRetain", "TFCD.deltaMerge", "TFCD.deltaPair"},
        "proof set changed",
    )
    return dict(
        **result,
        schema="tfcd.delta.lean.v1",
        native={
            k: digest(ROOT / "native" / k)
            for k in ("tfcd_delta.h", "pulse.c", "pulse_delta.c", "delta_audit.c")
        },
        assumptions="Finite nonnegative squared distances with a cap. Kept distances are a subset and have a surviving minimum or the cap. Conditional proof, separate from C memory behavior, clock deadlines and semantic labels.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arg = parser.parse_args()
    doc = verify()
    if arg.output:
        with arg.output.open("x", encoding="utf-8") as f:
            print(json.dumps(doc, sort_keys=True, indent=2), file=f)
    else:
        ensure(
            doc == json.loads((ROOT / "research/evidence/delta-formal.json").read_bytes()),
            "different delta proof",
        )
    print("Lean delta OK", len(doc["axioms"]), doc["exact_equalities_and_inequalities"])
