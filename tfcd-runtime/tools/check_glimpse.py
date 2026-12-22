"""Run the conditional voting, integer division and range proofs with the pinned Lean kernel."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def verify():
    facts = [
        "2*19968*2*19968 < 2147483647",
        "3*19968*19968 < 2147483647",
        "24*3*39936*39936 < 2^63",
        "25*25*3*19968*19968 < 2^63",
        "3*19968*19968*(3*19968*19968) < 2^61",
        "4*625*69173*69173 < 2^63",
        "69172*69172 > 4*3*19968*19968",
        "24*16-1 = 383",
        "9*383 = 3447",
    ]
    checks = [f"example : ({v} : Prop) := by decide +kernel" for v in facts]
    result = check_lean(ROOT / "formal/Glimpse.lean", checks, 6)
    ensure(
        set(result["axioms"])
        == {
            "TFCD.glimpse" + key
            for key in ("Lead", "Partial", "Normalize", "Square", "Range", "Shortcut")
        },
        "unexpected theorem",
    )
    return dict(
        **result,
        schema="tfcd.motion.proof.v1",
        native={
            name: digest(ROOT / "native" / name)
            for name in ("glimpse.c", "glimpse_audit.c", "tfcd_glimpse.h")
        },
        assumptions="The measurements satisfy the stated integer rounding bounds and the 25 lengths can be shifted by the minimum, leaving 23 interior entries and two endpoints. The voting inequalities assume correct per-tree bounds. This does not verify a C implementation, clock, energy use, or label truth.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    opt = p.parse_args()
    report = verify()
    if opt.output:
        write(opt.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/glimpse-formal.json").read_bytes())
        ensure(all(report[k] == stored[k] for k in report if k != "lean"), "glimpse proof changed")
    print(report["lean"], list(report["axioms"]))
