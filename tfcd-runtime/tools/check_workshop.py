"""Check the witness-cover property plus conditional reasoning and scheduling lemmas."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.recipes import LEGAL, RULES, SLOTS
from tfcd.relations import witnesses
from tfcd.trace import ensure


def verify():
    checks = []
    for lamp in SLOTS:
        for i, terms in enumerate(RULES):
            if LEGAL[lamp] >> i & 1:
                points = list(witnesses(lamp, i))
                checks.append(
                    f"example : TFCD.shopCovered {1 << lamp} {list(terms)} {points} = true := by decide +kernel"
                )
    ensure(len(checks) == 400, "fixed gate family")
    result = check_lean(ROOT / "formal/Workshop.lean", checks, 5)
    ensure(
        set(result["axioms"])
        == {"TFCD.shop" + s for s in ("Coverage", "Revoke", "Credit", "Boundary", "Agreement")},
        "proof set",
    )
    return dict(
        **result,
        schema="tfcd.workshop.lean.v1",
        inputs={
            k: digest(ROOT / "src" / "tfcd" / f"{k}.py")
            for k in ("recipes", "relations", "materials", "workshop")
        },
        assumptions="Stable monotone predicates on ordered inputs. The truthful local rule must survive. The kernel checks witness coverage on masks without the target lamp for 400 candidate pairs. No guarantee under hidden drift, false identities, hardware failure or incorrect observations. No proof of executable equivalence.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    options = p.parse_args()
    data = verify()
    if options.output:
        ensure(not options.output.exists(), "pick a fresh path")
        write(options.output, data)
    else:
        ensure(
            json.loads((ROOT / "research/evidence/workshop-formal.json").read_bytes()) == data,
            "changed workshop proof",
        )
    print("Lean workshop OK", len(data["axioms"]), data["exact_equalities_and_inequalities"])
