"""Check causal ordering and accounting of the single-write effects."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from entry_swap_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.esTelescopes",
    "TFCD.esReverse",
    "TFCD.esNoChange",
    "TFCD.esJoin",
    "TFCD.esDeterministic",
    "TFCD.esCausality",
    "TFCD.esLimit",
    "TFCD.esIdentity",
    "TFCD.esLate",
    "TFCD.esOpposite",
    "TFCD.esObserved",
}
SAVED = ROOT / "research/evidence/entry-swap-formal.json"


def examples():
    checks = []
    source = json.loads((ROOT / "research/evidence/entry-swap.json").read_bytes())
    for p in source["panels"]:
        for person in p["people"]:
            for d in person["directions"]:
                for j, _, _, first, changed, rescued, harmed, net in d["changes"]:
                    require((first == -1) == (changed == 0), "first change")
                    checks.append(
                        f"example : TFCD.esEffect {j} {max(0, first)} {changed} {sum(rescued)} {sum(harmed)} ({net}) := by decide +kernel"
                    )
    require(len(checks) == 1048, "write interventions")
    return checks


def verify():
    require(sha(ROOT / "research/ENTRY_SWAP_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/EntrySwap.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.entry-swap-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/entry_swap_scores.py"),
        scope="A common suffix preserves equal states. Differences telescope separately in each direction. The trace and controller are checked by replay.",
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
    print("Verified", len(NAMES), "entry-swap theorems,", result["examples"], "finite examples.")
