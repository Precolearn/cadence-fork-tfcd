"""Bind a rejected proposal to its recipient and verify that one recheck suffices."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from personal_limit_scores import Account
from veto_memory_scores import PLAN, permitted

from tfcd.artifacts import write

NAMES = {
    "TFCD.vetoOff",
    "TFCD.vetoRequired",
    "TFCD.vetoSame",
    "TFCD.vetoOther",
    "TFCD.vetoStays",
    "TFCD.vetoAccepted",
    "TFCD.vetoYes",
    "TFCD.vetoNo",
    "TFCD.vetoPrepaid",
    "TFCD.vetoCurrent",
}
SAVED = ROOT / "research/evidence/veto-memory-formal.json"


def examples():
    tests = []
    for n in range(5):
        for values in product(range(4), repeat=n):
            schedule = [(60 + i, v // 2) for i, v in enumerate(values)] + [(60 + n, 1)]
            decisions = [(v % 2, 1, 0) for v in values]
            allowed = permitted(schedule, decisions, "veto")
            expr = "false"
            for v in values:
                same = str(v > 1).lower()
                ok = str(bool(v % 2)).lower()
                expr = f"(TFCD.vetoNext {expr} {same} {ok})"
            tests.append(
                f"example : TFCD.vetoFree true {expr} = {str(allowed).lower()} := by decide +kernel"
            )
    for v, e, b in product(range(-4, 9), [False, True], [False, True]):
        book = Account(v, b)
        for add in (0, 1):
            score = book.minimum(e, add)
            tests.append(
                f"example : TFCD.vetoFloor ({v + add}) {str(e).lower()} {str(bool(b or add)).lower()} = ({score}) := by decide +kernel"
            )
    return tests


def verify():
    require(sha(ROOT / "research/VETO_MEMORY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/VetoMemory.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.veto-memory-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/veto_memory_scores.py"),
        account=sha(ROOT / "tools/personal_limit_scores.py"),
        scope="Individual rejection and the change to a certified free action when a fresh response is required. Future action changes and real-world availability are outside this arithmetic claim.",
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
    print("Verified ten veto-memory theorems,", result["examples"], "finite examples.")
