"""Check the global and individual lower bounds for paid and unpaid disputes."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from personal_limit_scores import PLAN, Account

from tfcd.artifacts import write

NAMES = {
    "TFCD.personalSound",
    "TFCD.personalAttained",
    "TFCD.personalFree",
    "TFCD.personalSingle",
    "TFCD.personalLate",
    "TFCD.personalLatePair",
    "TFCD.personalAgree",
    "TFCD.personalExposed",
    "TFCD.personalBoth",
    "TFCD.personalShared",
}
SAVED = ROOT / "research/evidence/personal-limit-formal.json"


def examples():
    tests = []
    for d, s, u, k in product(range(4), range(4), range(4), range(2)):
        book = Account(d + s - u, s > 0)
        for add, corrected in product(range(2), range(min(1, u) + 1)):
            value = book.minimum(not k, add, corrected)
            tests.append(
                f"example : TFCD.personalBound {d} {s + add + corrected} {u - corrected} {k} = ({value} : Int) := by decide +kernel"
            )
    return tests


def verify():
    require(sha(ROOT / "research/PERSONAL_LIMIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PersonalLimit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.personal-limit-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/personal_limit_scores.py"),
        scope="Bounds conditional on a maximum of one wrong raw vote, including a later answer about an unpaid earlier action. Admission counts and replay are checked separately.",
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
    print("Verified ten personal-limit theorems,", result["examples"], "finite examples.")
