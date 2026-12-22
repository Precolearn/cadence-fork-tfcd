"""Check the masked-observation counterexample and all admissible three-slot rotations."""

import argparse
import json
from itertools import permutations, product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.selective import Attention
from tfcd.trace import ensure


def verify():
    checks = []
    for rotation in permutations(range(3)):
        for y in range(8):
            listener = Attention()
            for j in rotation:
                plan = listener.request(cycle=rotation)
                ensure(plan.missing == j, "rotation failed")
                bits = tuple(None if i == j else (y >> i) & 1 for i in range(3))
                result = listener.receive(bits, gap=False, cycle=rotation)
                ensure(y in result.options and y ^ (1 << j) in result.options, "bad completions")
                actual = str(bool(y >> j & 1)).lower()
                guess = str(bool(result.hidden)).lower()
                errors = int(y != result.guess)
                checks.append(
                    f"example : TFCD.wrongBit {guess} {actual} = {errors} ∧ TFCD.wrongBit {guess} (!{actual}) = {1 - errors} := by decide +kernel"
                )
            ensure(listener.used == 0, "unfinished block")

    for y, z in product(range(8), repeat=2):
        listener = Attention()

        def respond(bits, listener=listener):
            i = listener.request().missing
            return listener.receive(tuple(None if j == i else bits >> j & 1 for j in range(3)), gap=False)

        one = respond(y)
        two = respond(z)
        common = one.request.visible & two.request.visible
        ensure(two.changed == ((y ^ z) & common), "not a direct observation")
        checks.append(
            f"example : ({two.changed} : Nat) = (({y} ^^^ {z}) &&& {common}) := by decide +kernel"
        )

    proof = check_lean(ROOT / "formal/Selective.lean", checks, 4)
    ensure(
        set(proof["axioms"])
        == {
            "TFCD.selectiveUnseen",
            "TFCD.selectiveParity",
            "TFCD.selectiveBudget",
            "TFCD.selectiveChange",
        },
        "proof names",
    )
    return dict(
        **proof,
        schema="tfcd.selective.proof.v1",
        cases=len(checks),
        algorithm=digest(ROOT / "src/tfcd/selective.py"),
        scope="Adaptive deterministic learners with identical visible transcripts, binary hidden outcomes and no other feedback. A repeated request may be encoded in state. Three distinct omissions per block. Different trusted readings at one common site imply different masks. No guarantee on real data, sensors, energy or implementation equivalence.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/selective-formal.json").read_bytes())
        ensure(all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof")
    print(report["lean"], report["cases"], list(report["axioms"]))
