"""Check the prefix criterion, settlement theorem and quantized sensor boundaries."""

import argparse
import json
from math import isqrt
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.movement import BOUND, SCALE, SECOND
from tfcd.trace import ensure


def verify():
    ensure((SCALE, SECOND, BOUND) == (128, 25, 19968), "threshold scale changed")
    checks = []
    for n in range(1, 26):
        for y in (0, 128, BOUND):
            h = n * 25 * 128 * 128
            test = n * y * y
            checks.append(
                f"example : (({n}:Int)*({test}) ≤ 25*25*3*19968*19968 ∧ ({n}:Int)*(25*128*128) = {h}) := by decide +kernel"
            )
    for i in (-177, -2, -1, 0, 1, 47, 1038):
        target = (128 * 25) ** 2 + i
        v = isqrt(target)
        checks.append(
            f"example : (({v}:Nat)*{v} ≤ {target} ∧ {target} < ({v}+1)*({v}+1) ∧ {v}/25 = {v // 25}) := by decide +kernel"
        )
    proof = check_lean(ROOT / "formal/Cutoff.lean", checks, 5)
    ensure(
        set(proof["axioms"])
        == {"TFCD.cutoff" + n for n in ("Increment", "Step", "Tail", "Root", "Complete")},
        "missing proof",
    )
    return dict(
        **proof,
        schema="tfcd.cutoff.proof.v1",
        cases=len(checks),
        algorithm={k: digest(ROOT / f"src/tfcd/{k}.py") for k in ("movement", "cutoff")},
        assumptions="The exact integer prefix describes the same already quantized samples as the complete 25-vector sum. The supplied floor square root satisfies both inequalities. Partial windows are not classified. This proof does not cover quantization, software, clocks, energy, sensor accuracy or other movement features.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/cutoff-formal.json").read_bytes())
        ensure(
            all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof or algorithm"
        )
    print(report["lean"], report["cases"], list(report["axioms"]))
