"""Cross-check all reachable delay decisions with the abstract service bound."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.agent import MAXIMUM, checkpoint
from tfcd.artifacts import digest, write
from tfcd.trace import ensure

PROOFS = (
    "imuAccumulate",
    "imuSafe",
    "imuComplete",
    "waitBound",
    "eventSaved",
    "batchInvariant",
    "batchReplay",
)


def verify():
    tests = set()
    total = 0
    for limit in range(1, MAXIMUM + 1):
        for changed, cut in product((False, True), repeat=2):
            out = [0 if checkpoint(limit, x + 1, changed, cut) else x + 1 for x in range(limit)]
            force = str(changed or cut).lower()
            total += len(out)
            tests.add(
                f"example : (List.range {limit}).map (fun n => TFCD.service {limit} n {force}) = {out} := by decide +kernel"
            )
    lean = check_lean(ROOT / "formal/Agent.lean", sorted(tests), len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing proof")
    return dict(
        **lean,
        schema="tfcd.agent-proof.v1",
        cases=total,
        periods=MAXIMUM,
        groups=len(tests),
        files={
            f: digest(ROOT / f)
            for f in ("src/tfcd/agent.py", "src/tfcd/imu.py", "sensor/tfcd_imu.h", "sensor/src/lib.rs")
        },
        scope="Integer bounds for a checked site, packet length, service decisions and replay of the deterministic fold from the actual durable prefix. Successful atomic writes only. No refinement theorem for the code, foreign calls, sender retention, filesystem or power.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/agent-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "proof changed")
    print(doc["lean"], doc["cases"], list(doc["axioms"]))
