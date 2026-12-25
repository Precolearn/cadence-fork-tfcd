"""Link the raw voting model to the machine-checked per-path prefix inequality."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from settled_credit_scores import PROTOCOL, schedule

from tfcd.artifacts import write

EXPECTED = {"TFCD.creditChangeBound", "TFCD.creditRemaining", "TFCD.creditPrefixSafe"}
SAVED = ROOT / "research/evidence/settled-credit-formal.json"


def replay(outcomes, flip):
    n, route = schedule(outcomes, "two", flip)
    valid = paid = 0
    bits = []
    for right, (chosen, fee) in zip(outcomes, route, strict=True):
        a = bool(right) ^ (fee >= 1 and flip == paid + 1)
        b = bool(right) ^ (fee == 2 and flip == paid + 2)
        bits.append(f"⟨{str(bool(right)).lower()}, {str(a).lower()}, {str(b).lower()}⟩")
        paid += fee
        valid += chosen * (1 if right else -1)
        require(valid >= 0, "prefix below local")
    require(n == paid, "fee")
    row = "[" + ", ".join(bits) + "]"
    return f"example : (faults .first {row}, gain .first {row}, charge .first {row}) = ({int(flip > 0)}, {valid}, {paid}) := by decide +kernel"


def certify():
    require(sha(ROOT / "research/SETTLED_CREDIT_PROTOCOL.md") == PROTOCOL, "protocol")
    checks = []
    for history in product((0, 1), repeat=4):
        count, _ = schedule(history, "two")
        checks.extend(replay(history, k) for k in range(count + 1))
    # Two correlated false C votes can immediately cost the first point.
    checks.append(
        "example : (faults .first [⟨false,true,true⟩], gain .first [⟨false,true,true⟩]) = (2, -1) := by decide +kernel"
    )
    checks[0] = "open TFCD TFCD.Credit\n" + checks[0]
    proof = check_lean(ROOT / "formal/SettledCredit.lean", checks, 3)
    require(set(proof["axioms"]) == EXPECTED, "proof set")
    return dict(
        **proof,
        schema="tfcd.settled-credit-formal.v1",
        protocol=PROTOCOL,
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/settled_credit_scores.py"),
        examples=len(checks),
        scope="One path. Two successful double checks, then one direct choice and single answers. At most one wrong raw reply in that path.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    found = certify()
    if args.output:
        require(not args.output.exists(), "output exists")
        write(args.output, found)
    else:
        saved = json.loads(SAVED.read_bytes())
        require({**found, "lean": saved["lean"]} == saved, "formal evidence")
    print("Verified the cumulative floor and", found["examples"], "voting examples.")
