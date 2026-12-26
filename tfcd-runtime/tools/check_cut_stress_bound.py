"""Verify prefix elimination and the supplied signed floor of every stress interval."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from cut_stress_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.stressAdvance",
    "TFCD.stressBefore",
    "TFCD.stressGone",
    "TFCD.stressEarliest",
    "TFCD.stressUniform",
    "TFCD.stressMin",
    "TFCD.stressMeanMask",
    "TFCD.stressPeak",
    "TFCD.stressOneWorld",
    "TFCD.stressCount",
}
SAVED = ROOT / "research/evidence/cut-stress-formal.json"


def examples():
    checks = []
    source = json.loads((ROOT / "research/evidence/cut-stress.json").read_bytes())
    records = source["band"]["records"]
    require(len(records) == 1556, "joint ranges")
    for _, _, v, _, _, n in records:
        checks.append(f"example : TFCD.stressBlock ({v}) {n} := by decide +kernel")
    for v in range(-3, 4):
        for n in range(5):
            ok = v < 0 and n > 0
            checks.append(
                f"example : {' ' if ok else '¬ '}TFCD.stressBlock ({v}) {n} := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/CUT_STRESS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CutStress.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cut-stress-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cut_stress_scores.py"),
        scope="Earliest elimination under a nonempty previous prefix. The kernel checks each supplied margin and its negative witness count. Replay verifies the inputs.",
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
    print("Verified", len(NAMES), "cut-stress theorems,", result["examples"], "finite examples.")
