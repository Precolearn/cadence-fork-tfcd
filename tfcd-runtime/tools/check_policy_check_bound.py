"""Prove the per-batch veto and check the fixed candidates."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from policy_check_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.policyHead",
    "TFCD.policyCounter",
    "TFCD.policyBoth",
    "TFCD.policyAnyLoss",
    "TFCD.policyDelayOnly",
    "TFCD.policyRelative",
    "TFCD.policyLocal",
    "TFCD.policyBadTime",
    "TFCD.policyNoDrop",
    "TFCD.policyVeto",
    "TFCD.policyGap",
    "TFCD.policyLate",
}
SAVED = ROOT / "research/evidence/policy-check-formal.json"


def examples():
    book = json.loads((ROOT / "research/evidence/policy-check.json").read_bytes())
    require(len(book["starts"]) == 200 and not book["graded"]["passing"], "scope")
    checks = []
    for key, row in book["graded"]["arms"].items():
        idx = book["order"].index(key)
        for w in ("fixed", "reversing"):
            gap = [v[idx] - v[0] for v in book["now"][w]]
            total, worst, n, where = row["margins"][w]["K48"]
            require(
                [sum(gap), min(gap), sum(v < 0 for v in gap), book["starts"][gap.index(min(gap))]]
                == [total, worst, n, where],
                "minimum",
            )
            checks.append(
                f"example : ({total} : Int) > 0 ∧ (({worst}:Int)<0 ↔ {n}>0) := by decide +kernel"
            )
        for q in book["late"][key]:
            t = q["normal"][5:9]
            require(len(t) == 4 and not q["failed"], "trial")
            checks.append(
                f"example : 1 ≤ {min(t)} ∧ {max(t)} ≤ 42 ∧ {sum(q['stages'])}=0 := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/POLICY_CHECK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PolicyCheck.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.policy-check-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/policy_check_scores.py"),
        scope="Paired batch noninferiority, relative retention, and simultaneous gates. No population guarantee or theorem about the compiled policy.",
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
    print("Verified", len(NAMES), "policy-check theorems,", result["examples"], "finite examples.")
