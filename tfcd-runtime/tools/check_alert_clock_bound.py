"""Check rotation support, gain bounds and the clock at a delayed report."""

import argparse
import json
from pathlib import Path

from alert_clock_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.clockUpper",
    "TFCD.clockAny",
    "TFCD.clockExtreme",
    "TFCD.clockSaturated",
    "TFCD.clockTie",
    "TFCD.clockMoment",
    "TFCD.clockConvolution",
    "TFCD.clockFounder",
    "TFCD.clockEndpoint",
    "TFCD.clockBlind",
    "TFCD.clockOnlyOne",
    "TFCD.clockOnset",
}
SAVED = ROOT / "research/evidence/alert-clock-formal.json"


def examples():
    checks = []
    for k in range(1, 21):
        for j in range(k + 1):
            checks.append(
                f"example : {' ' if 0 < j < k else '¬ '}TFCD.clockSupport {j} {k} := by decide +kernel"
            )
    for a in range(6):
        for b in range(6):
            for c in range(6):
                xs = [a, b, c]
                n = sum(v > 0 for v in xs)
                checks.append(f"example : TFCD.clockPositive {xs} = {n} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/ALERT_CLOCK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/AlertClock.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.alert-clock-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/alert_clock_scores.py"),
        scope="Finite mass and positive support, timing, endpoint accounting and limits of donor discrimination. Replays and the exact shift products are separate.",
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
    print("Verified", len(NAMES), "alert-clock theorems,", result["examples"], "finite examples.")
