"""Cross-check compact integer exposure and loss against a direct Lean definition."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.duration import BINS, KEEP, PERIOD, UNIT, WINDOW, Counts, exposure
from tfcd.trace import ensure

PROOFS = (
    "riskSplit",
    "riskTotal",
    "cutSurvival",
    "eventCount",
    "scoreBin",
    "interiorRate",
    "windowCover",
    "tickOrder",
    "stableWait",
)


def verify():
    ensure(
        (BINS, KEEP, PERIOD, UNIT, WINDOW) == ((2, 3, 4, 8, 16, 32, 64, 128), 271, 16, 4096, 256),
        "changed forecast scope",
    )
    tests = []
    for start in range(0, 544, 16):
        present = [list(exposure(t)) for t in range(start, start + 16)]
        tests.append(
            f"example : (List.range 16).map (fun n => TFCD.exposed ({start}+n)) = {present} := by decide +kernel"
        )
    groups = 0
    for size in (0, 1, 2, 3, 8, 23, 60, 256, 359, 1_000_000):
        for hits in sorted({0, size, size // 2, min(1, size)}):
            rates = (1, 17, 200, 256, 1024, 1437, 2048, 3372, 4095)
            c = Counts((size,), (hits,))
            expected = [c.error((p,)) for p in rates]
            groups += len(expected)
            tests.append(
                f"example : {list(rates)}.map (TFCD.binLoss {size} {hits}) = {expected} := by decide +kernel"
            )
    all_bits = list(product(range(8), repeat=2))
    for s, y in all_bits:
        tests.append(f"example : ¬ TFCD.canConfirm {s} {s} {y} := TFCD.stableWait {s} {y}")
    lean = check_lean(ROOT / "formal/Duration.lean", tests, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing duration proof")
    return dict(
        **lean,
        schema="tfcd.duration-proof.v1",
        exposure=544,
        losses=groups,
        blocked=len(all_bits),
        files={
            f: digest(ROOT / f)
            for f in ("src/tfcd/duration.py", "src/tfcd/timing.py", "src/tfcd/intervals.py")
        },
        scope="Integer exposures, per-bin sum of squared errors, clamping, selection index bound and one-step exclusion in the abstract model. No general refinement, forecast accuracy, calibration or clock guarantee.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/duration-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "duration proof changed")
    print(doc["lean"], doc["exposure"], doc["losses"], doc["blocked"], list(doc["axioms"]))
