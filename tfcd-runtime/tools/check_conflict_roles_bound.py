"""Check inversion and matched contrasts of the eight-cell experiment."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from conflict_roles_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.roleRecoverLLL",
    "TFCD.roleRecoverLLH",
    "TFCD.roleRecoverLHL",
    "TFCD.roleRecoverLHH",
    "TFCD.roleRecoverHLL",
    "TFCD.roleRecoverHLH",
    "TFCD.roleRecoverHHL",
    "TFCD.roleRecoverHHH",
    "TFCD.roleEdges",
    "TFCD.roleInteraction",
    "TFCD.roleCommon",
    "TFCD.roleLost",
    "TFCD.roleStrict",
    "TFCD.roleSize",
}
SAVED = ROOT / "research/evidence/conflict-roles-formal.json"


def examples():
    from conflict_roles_scores import CUBE, factorial

    checks = []
    for k in range(36):
        rows = {
            c: int(i == k) if k < 8 else ((k + 7) * (i + 1) ** 2 + 9 * k * i) % 113 - 55
            for i, c in enumerate(CUBE)
        }
        args = " ".join(f"({v})" for v in rows.values())
        for term, y in dict(Total=sum(rows.values()), **factorial(rows)["effects"]).items():
            checks.append(f"example : TFCD.role{term} {args} = ({y}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/CONFLICT_ROLES_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ConflictRoles.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.conflict-roles-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/conflict_roles_scores.py"),
        scope="Full-factorial numerator inversion, separating common failures and unique addresses. These identities make no claim that trajectories use the same states.",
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
    print("Verified", len(NAMES), "conflict-roles theorems,", result["examples"], "finite examples.")
