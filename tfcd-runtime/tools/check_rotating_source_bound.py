"""Verify rotation quotas, overlap factors and the alignment contrast."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from rotating_source_draw import BASES
from rotating_source_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rsPairs",
    "TFCD.rsMultiplicity",
    "TFCD.rsOmit",
    "TFCD.rsVolume",
    "TFCD.rsOwn",
    "TFCD.rsRepeat",
    "TFCD.rsLeave",
    "TFCD.rsSplit",
    "TFCD.rsBound",
    "TFCD.rsBatches",
    "TFCD.rsReverse",
    "TFCD.rsReal",
    "TFCD.rsExtra",
    "TFCD.rsBalance",
}
SAVED = ROOT / "research/evidence/rotating-source-formal.json"


def examples():
    checks = []
    for batch in BASES:
        for line in batch:
            raw = str(list(map(int, line)))
            for seat in range(10):
                for role, n in enumerate((3, 3, 3, 1)):
                    checks.append(
                        f"example : TFCD.rsCount {raw} {seat} {role} = {n} := by decide +kernel"
                    )
    for p in range(-2, 3):
        for g in range(-2, 3):
            for u in range(-2, 3):
                values = [p, p - g, p - 2, p - u, p - g - u + 1]
                checks.append(
                    f"example : TFCD.rsDelta 0 ({p}) ({g}) 2 ({u}) 1 = {values} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/ROTATING_SOURCE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/RotatingSource.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.rotating-source-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/rotating_source_scores.py"),
        sampler=sha(ROOT / "tools/rotating_source_draw.py"),
        scope="Role counts for each table row plus exact paired contrast and omission identities. The controller and input streams are replayed separately.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify()
    if args.output:
        require(not args.output.exists(), "existing result")
        write(args.output, result)
    else:
        ref = json.loads(SAVED.read_bytes())
        require({**result, "lean": ref["lean"]} == ref, "formal comparison")
    print("Verified", len(NAMES), "rotating-source theorems,", result["examples"], "finite examples.")
