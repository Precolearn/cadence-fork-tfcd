"""Check rational contraction envelopes after reloading every proposed weight matrix."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import dormant_eval
import numpy as np
import wrist_clock_eval
from check_drift import ROOT, check_lean, literal

from tfcd.dormant import cost
from tfcd.trace import ensure


def exercise(models):
    checks = ["example : (9:Rat)/16 ≤ 66/100 := by decide +kernel"]
    largest = F()
    loaded = 0
    for key, model in models:
        ensure(model.profile == key, "different site")
        loaded += 1
        for solver in model.solvers:
            g = solver.graph
            ensure(np.array_equal(g.w, 4 * g.r.T), "not a quarter-strength return")
            value = cost(g.w)
            largest = max(largest, value)
            checks.append(f"example : {literal(value)} ≤ 9 := by decide +kernel")
    info = check_lean(ROOT / "formal/Dormant.lean", checks, 4)
    ensure(
        set(info["axioms"]) == {"TFCD.dormant" + s for s in ("Latch", "Contact", "Motor", "Cap")},
        "changed lemmas",
    )
    return dict(
        **info,
        schema="tfcd.dormant.lean.v1",
        circuits=loaded,
        max_squared_norm=str(largest),
        assumptions="Rational bounds on activation differences. Python reconstructs the return and sums the exact squared dyadics. The floating point kernel and task accuracy are outside this proof.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--study", type=Path, default=ROOT / "research/evidence/dormant.json")
    p.add_argument("--timed", type=Path, default=ROOT / "research/evidence/wrist-clock.json")
    args = p.parse_args()
    data = json.loads(args.study.read_bytes())
    dormant_eval.audit(data)
    timed = json.loads(args.timed.read_bytes())
    wrist_clock_eval.audit(timed, data)
    result = exercise(dormant_eval.all_networks(data, timed))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(result, sort_keys=True, indent=2), file=f)
    else:
        prior = json.loads((ROOT / "research/evidence/dormant-formal.json").read_bytes())
        ensure(prior == result, "altered proof")
    print("Lean reserve OK", result["circuits"], result["exact_equalities_and_inequalities"])


if __name__ == "__main__":
    main()
