"""Check binary replay equivalence, causal offsets and the intervention accounting."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from mode_site_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.msAgreement",
    "TFCD.msEligible",
    "TFCD.msPartition",
    "TFCD.msSwitch",
    "TFCD.msNotEquivalent",
    "TFCD.msEarliest",
    "TFCD.msReceipt",
    "TFCD.msLate",
    "TFCD.msOffByOne",
    "TFCD.msPair",
    "TFCD.msPairIndex",
    "TFCD.msSum",
    "TFCD.msR",
    "TFCD.msZero",
}
SAVED = ROOT / "research/evidence/mode-site-formal.json"


def examples():
    checks = []
    for j in (0, 1, 6, 430, 431, 570, 571, 572, *range(670, 680)):
        for t in range(j, j + 13):
            checks.append(
                f"example : TFCD.msKnown {j} {t} = {str(t >= j + 5).lower()} := by decide +kernel"
            )
    for a in ("true", "false"):
        for b in ("true", "false"):
            for c in ("true", "false"):
                v = b if a == "true" else c
                checks.append(f"example : TFCD.msChoose {a} {c} {b} = {v} := by decide +kernel")
    for c, e, r, s in [
        (51534, 51623, 51623, 51532),
        (19854, 19790, 19790, 19854),
        (18652, 18645, 18645, 18649),
        (55080, 55080, 55080, 55071),
    ]:
        checks.append(
            f"example : TFCD.msResidual {c} {e} {r} {s} = ({c - r - s + e}) := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/MODE_SITE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ModeSite.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.mode-site-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/mode_site_scores.py"),
        scope="Binary admission equivalence, earliest effect, paired identifiers and additive score accounting. No proof of classifier dynamics, learned state or trial effects.",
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
    print("Verified", len(NAMES), "mode-site theorems,", result["examples"], "finite examples.")
