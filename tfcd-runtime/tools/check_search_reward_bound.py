"""Certify the two search permissions and the spacing of every extra cut."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from search_reward_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.swFull",
    "TFCD.swNeg",
    "TFCD.swPos",
    "TFCD.swDisjoint",
    "TFCD.swCover",
    "TFCD.swDiff",
    "TFCD.swFailure",
    "TFCD.swRange",
    "TFCD.swApart",
    "TFCD.swLast",
    "TFCD.swRepair",
}
SAVED = ROOT / "research/evidence/search-reward-formal.json"


def examples():
    checks = []
    for mask in range(32):
        a, b, r, c, t = [bool(mask & (1 << i)) for i in range(5)]
        bit = str(c and t and (a if r else b)).lower()
        flags = " ".join(str(v).lower() for v in (a, b, r, c, t))
        checks.append(f"example : TFCD.swGate {flags} = {bit} := by decide +kernel")
    for i in range(20):
        for p in range(4):
            for k in range(4):
                offset = 8 + (11 * i + 5 * p + 7 * k) % 17
                checks.append(f"example : TFCD.swOffset {i} {p} {k} = {offset} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SEARCH_REWARD_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SearchReward.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.search-reward-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/search_reward_scores.py"),
        scope="Partition at fixed state, integer differences and cut spacing. Does not infer long-term effects from a local decision.",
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
    print("Verified", len(NAMES), "search-reward theorems,", result["examples"], "finite examples.")
