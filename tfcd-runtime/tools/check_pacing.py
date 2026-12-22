"""Check the paired timing bounds and the threshold and tail integer cases."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.pacing import interval
from tfcd.trace import ensure

PROOFS = ("positiveDelay", "largeWake", "wakeBound", "noEarly", "shrinkWake")


def verify():
    checks = []
    cases = 0
    for start in (0, 800, 7999970, 8000000, 8000030, 39999980, 999999980, 119999999980):
        values = list(range(start, start + 40))
        results = [interval(v) for v in values]
        checks.append(f"example : {values}.map TFCD.sleepSlice = {results} := by decide +kernel")
        cases += len(results)
    lean = check_lean(ROOT / "formal/Pacing.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing pacing proof")
    return dict(
        **lean,
        schema="tfcd.pacing-proof.v1",
        cases=cases,
        files={"src/tfcd/pacing.py": digest(ROOT / "src/tfcd/pacing.py")},
        scope="Integer request sizes, stopping condition and bounds conditional on a given raw clock ratio and explicit extra scheduling delay. No proof of Linux wake latency, physical clock rate or hard deadlines.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/pacing-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "pacing proof changed")
    print(doc["lean"], doc["cases"], list(doc["axioms"]))
