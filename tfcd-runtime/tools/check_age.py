"""Clock, information-delay and action-invariance lemmas for the shadow observer."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def verify():
    checks = [
        f"example : TFCD.agePick {str(available).lower()} 99 {99 + age} {99 + age + extra} 8000000 {p} {1 - p} = {1 - p if available and age + extra <= 8000000 else p} := by decide +kernel"
        for p in (0, 1)
        for available in (True, False)
        for age in (7999999, 8000000, 8000001)
        for extra in (0, 1, 2)
    ]
    checks += [
        "example : (678 : Nat) = 113 * 6 := by decide +kernel",
        "example : (20 : Nat) * (113+1) = 2280 := by decide +kernel",
    ]
    result = check_lean(ROOT / "formal/Age.lean", checks, 5)
    ensure(
        set(result["axioms"]) == {"TFCD.age" + k for k in ("Late", "Slow", "Span", "Trigger", "Clip")},
        "proof set",
    )
    return dict(
        **result,
        schema="tfcd.age.lean.v1",
        native={
            k: digest(ROOT / "native" / k) for k in ("tfcd_age.h", "age.c", "age_trial.c", "age_audit.c")
        },
        assumptions="Ordered natural clocks and a binary selector. The fixed cost bound assumes timely service or enough slack for the next tick. The margin lemma is over signed integers in common units. No verification of machine code, floating-point error, timer behavior, scheduler fairness or task accuracy.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = verify()
    if args.output:
        ensure(not args.output.exists(), "choose fresh report")
        write(args.output, data)
    else:
        ensure(
            data == json.loads((ROOT / "research/evidence/age-formal.json").read_bytes()),
            "age proof drift",
        )
    print("Lean age OK", len(data["axioms"]), data["exact_equalities_and_inequalities"])
