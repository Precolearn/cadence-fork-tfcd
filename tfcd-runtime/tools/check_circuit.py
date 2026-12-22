"""Check button-based separation and enumerate the finite Python simulator in Lean."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.circuits import CLASSES, DOMAIN, MECHANISMS, diagnose, prepare, pulse
from tfcd.trace import ensure


def verify():
    tests = []
    for r, state in product(MECHANISMS, range(8)):
        out, tab = divmod(r, 16)
        a, b, c = (state >> i & 1 for i in range(3))
        arg = f"{out} {tab} {a} {b} {c}"
        actual = prepare(r, state)
        tests.append(f"example : TFCD.sample {arg} = {actual} := by decide +kernel")
        if actual != state:
            continue
        group = CLASSES[DOMAIN[r]]
        picked = diagnose(DOMAIN[r], group)
        ensure(picked.worst == 1 and len(set(picked.outcomes)) == len(group), "not diagnostic")
        for button in range(3):
            following = pulse(r, state, button)
            if any(m // 16 == button for m in group):
                ensure((following ^ state) == ((1 << out) | (1 << button)), "wrong set of changed sites")
                ensure(len({pulse(v, state, button) for v in group}) == len(group), "collision")
            tests.append(f"example : TFCD.pulse {arg} {button} = {following} := by decide +kernel")
    lean = check_lean(ROOT / "formal/Circuit.lean", tests, 6)
    expected = {
        "changedPositions",
        "onePulse",
        "passiveAmbiguity",
        "safePrediction",
        "symmetricXor",
        "outdatedDirection",
    }
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in expected}, "missing proof")
    return dict(
        **lean,
        schema="tfcd.circuit.proof.v1",
        cases=len(tests),
        files={f: digest(ROOT / "src/tfcd" / f) for f in ("circuits.py", "joint_rules.py")},
        scope="Single deterministic output, fixed other inputs and reliable readings of the complete state. Separation by clamping a candidate output. Goal validity requires the true mechanism to remain included. Exhaustive Python/Lean checks of the three-bit simulator only.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify()
    if args.output:
        write(args.output, result)
    else:
        recorded = json.loads((ROOT / "research/evidence/circuit-formal.json").read_bytes())
        ensure(all(k == "lean" or recorded[k] == v for k, v in result.items()), "changed proof")
    print(result["lean"], result["cases"], list(result["axioms"]))
