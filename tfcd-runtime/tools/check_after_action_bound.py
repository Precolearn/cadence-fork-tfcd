"""Check the no-borrow result on all histories and test post-action accounting."""

import argparse
import json
from itertools import product
from pathlib import Path

from after_action_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.postStart",
    "TFCD.postClosed",
    "TFCD.postEverywhere",
    "TFCD.postNeed",
    "TFCD.postReceipt",
    "TFCD.postReserve",
    "TFCD.postOnlyOne",
    "TFCD.postNaive",
}
SAVED = ROOT / "research/evidence/after-action-formal.json"


def examples():
    tests = []
    for n in range(6):
        for x in product((0, 1), repeat=n):
            word = "[" + ",".join("true" if b else "false" for b in x) + "]"
            for period in (1, 2, 3):
                net = sum(2 * b - 1 for b in x[::period])
                tests.append(
                    f"example : TFCD.postNet (fun history => decide (history.length % {period} = 0)) {word} = ({net}) := by decide +kernel"
                )
    return tests


def verify():
    require(sha(ROOT / "research/AFTER_ACTION_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/AfterAction.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.after-action-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/after_action_scores.py"),
        scope="Fixed visible inputs and random seed, either current outcome possible, all finite histories protected. The reserve lemma assumes its stated count inequalities. The replay and dynamic program are checked separately.",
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
    print("Verified eight timing and accounting theorems,", result["examples"], "finite examples.")
