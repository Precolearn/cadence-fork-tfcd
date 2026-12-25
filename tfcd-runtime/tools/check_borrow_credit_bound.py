"""Check the balance proof against the actual query sequence, including a joint-fault counterexample."""

import argparse
import json
from itertools import product
from pathlib import Path

from borrow_credit_scores import PROTOCOL, simulate
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

SAVED = ROOT / "research/evidence/borrow-credit-formal.json"
EXPECTED = {"TFCD.borrowStep", "TFCD.borrowRemainder", "TFCD.borrowPrefixSafe"}


def replay(stream, fault):
    count, actions = simulate(stream, "am", fault)
    net = paid = 0
    examples = []
    for (signal, truth), (take, fee) in zip(stream, actions, strict=True):
        first = truth ^ (fee > 0 and fault == paid + 1)
        second = truth ^ (fee > 1 and fault == paid + 2)
        answers = (signal in (3, 7, 11, 15), truth, first, second)
        examples.append("⟨" + ",".join(str(bool(x)).lower() for x in answers) + "⟩")
        paid += fee
        net += take * (1 if truth else -1)
        require(net >= 0, "unprotected prefix")
    require(count == paid, "cost")
    events = "[" + ",".join(examples) + "]"
    return f"example : (faults start {events}, gain start {events}, charge start {events}) = ({int(fault > 0)}, {net}, {paid}) := by decide +kernel"


def certify():
    require(sha(ROOT / "research/BORROW_CREDIT_PROTOCOL.md") == PROTOCOL, "protocol")
    alphabet = tuple(product((3, 6), (False, True)))
    streams = list(product(alphabet, repeat=3))
    streams.extend(
        (
            ((3, True), (6, True), (6, True), (3, False), (3, True), (3, False)),
            ((7, True), (11, False), (15, True), (6, False), (11, True)),
            ((5, True), (3, False), (3, False), (9, True), (11, False), (7, True)),
        )
    )
    checks = []
    for stream in streams:
        cost, _ = simulate(stream, "am")
        checks.extend(replay(stream, t) for t in range(cost + 1))
    checks.append(
        "example : (faults start [⟨true,false,true,true⟩], gain start [⟨true,false,true,true⟩]) = (2, -1) := by decide +kernel"
    )
    checks[0] = "open TFCD.Borrow\n" + checks[0]
    proof = check_lean(ROOT / "formal/BorrowCredit.lean", checks, 3)
    require(set(proof["axioms"]) == EXPECTED, "proof set")
    return dict(
        **proof,
        schema="tfcd.borrow-credit-formal.v1",
        protocol=PROTOCOL,
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/borrow_credit_scores.py"),
        examples=len(checks),
        scope="Per-stream prefix gain with any eligibility signal and at most one erroneous raw reply. No promise on fees or per-recipient results.",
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
    print("Verified the borrowing bound and", found["examples"], "voting examples.")
