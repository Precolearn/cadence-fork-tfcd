"""Check finite path guards for the six interactive environments, with formal stop and composition rules."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.light_route import Boundary, execute, plan
from tfcd.trace import ensure

MODES = (6, 9, 22, 25, 38, 41)
TASKS = (
    ("ABA",),
    ("ABC",),
    ("ABCD",),
    ("ABABAB",),
    ("ABA", "ABC"),
    ("ABC", "ABA"),
    ("ABABAB", "ABABAB"),
    ("ABA",) * 8,
)
PROOFS = (
    "mismatchAtStart",
    "limitedWalk",
    "boundedByQuota",
    "verifiedWalk",
    "commonEffect",
    "stopAtFirstError",
    "oneToOneTransfer",
    "sharedEnd",
)


def verify():
    tests = []
    states = set()
    for believed, words in product(MODES, TASKS):
        for guard in (None, 0, 1, 2):
            bound = Boundary(protected=guard)
            p = plan((believed,), words, bound)
            proposal = p.common.first
            if not proposal:
                continue
            ensure(proposal.conforms(words, bound), "invalid binding")
            starts = proposal.states[0]
            micro = list(zip(proposal.keys, proposal.states[1:], strict=True))
            for true in MODES:
                out, invert = true // 16, int(true % 16 == 9)
                data = execute(true, proposal)
                states.add(data.status)
                expression = f"example : TFCD.simulate {out} {invert} {starts} {micro} = {list(data.states)} := by decide +kernel"
                tests.append(expression)
    tests = sorted(set(tests))
    ensure(states == {"start", "done", "changed"}, "missing guard")
    lean = check_lean(ROOT / "formal/Crossing.lean", tests, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing proof")
    return dict(
        **lean,
        schema="tfcd.transfer-proof.v1",
        cases=len(tests),
        files={f: digest(ROOT / "src/tfcd" / f) for f in ("light_route.py", "circuits.py")},
        scope="Abstract deterministic trajectories with complete feedback, reliable comparisons and one command per step. Compliance with a predicted path requires the actual mechanism to be included in the version space. Finite checks on observations for the six interactive parity configurations only.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/crossing-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "proof changed")
    print(doc["lean"], doc["cases"], list(doc["axioms"]))
