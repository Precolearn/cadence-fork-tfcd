"""Compare argument repetition, substitution and permutation against the list model."""

import argparse
import json
from itertools import permutations, product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.constructions import MAX_REPEAT, expand, hypotheses
from tfcd.trace import ensure


def verify():
    checks = []
    for code in permutations((0, 1, 2, 3)):
        words = tuple(tuple(str(code[k]) for k in part) for part in ((0,), (1, 2), (2, 3), (3, 3)))
        for p in ((0, 1), (1, 0), (0, 1, 1), (0, 1, 0, 1), (2, 3, 1, 0)):
            answer = expand(p, words)
            readings = list(map(int, answer))
            args = [[int(a) for a in x] for x in words]
            checks.append(
                f"example : TFCD.spell ({list(p)} : List Nat) (fun i => ({args} : List (List Nat))[i]?.getD []) = {readings} := by decide +kernel"
            )
    ambiguous = 0
    for values in product((("0",), ("0", "1"), ("0", "0"), ("1",)), repeat=2):
        table = {}
        for n in range(2, MAX_REPEAT + 1):
            for p in product(range(2), repeat=n):
                if len(set(p)) == 2:
                    table.setdefault(expand(p, values), set()).add(p)
        for target, choices in table.items():
            ensure(hypotheses(values, target) == choices, "incomplete order search")
            ambiguous += int(len(choices) > 1)
    proof = check_lean(ROOT / "formal/Phrase.lean", checks, 5)
    ensure(
        set(proof["axioms"])
        == {"TFCD.phrase" + n for n in ("Bind", "Transport", "Scope", "Twins", "Separate")},
        "missing proof",
    )
    return dict(
        **proof,
        schema="tfcd.phrase.proof.v1",
        cases=len(checks),
        ambiguous=ambiguous,
        algorithm=digest(ROOT / "src/tfcd/constructions.py"),
        assumptions="Finite list programs with exact whole arguments. Consistency can select a unique meaning only for the stipulated pair. No theorem about choice of atoms, coverage, grammar induction, exploration, safety or real-world language.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/phrase-formal.json").read_bytes())
        ensure(
            all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof or algorithm"
        )
    print(report["lean"], report["cases"], list(report["axioms"]))
