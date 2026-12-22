"""Check the fresh positive and negative arguments separately from candidate learning."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def verify():
    checks = [
        f"example : TFCD.inhibits {x} = {str(x % 2 == 0).lower()} := by decide +kernel"
        for x in range(128)
    ]
    result = check_lean(ROOT / "formal/Witness.lean", checks, 4)
    ensure(
        set(result["axioms"]) == {"TFCD.fresh" + s for s in ("Path", "Cut", "Excluded", "Limit")},
        "proof set",
    )
    return dict(
        **result,
        schema="tfcd.witness.lean.v1",
        code={k: digest(ROOT / "src" / "tfcd" / f"{k}.py") for k in ("witness", "confirm")},
        assumptions="Finite derivations from empty stock, no consumption, truthful observations of one fixed environment. Negative cuts additionally need monotone enabling. No assumption on the learned analogies. No verification of sensors, kernel scheduling, the program or model fidelity.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    flags = p.parse_args()
    data = verify()
    if flags.output:
        ensure(not flags.output.exists(), "pick a new path")
        write(flags.output, data)
    else:
        ensure(
            data == json.loads((ROOT / "research/evidence/witness-formal.json").read_bytes()),
            "changed proof",
        )
    print("Lean witness OK", len(data["axioms"]), data["exact_equalities_and_inequalities"])
