"""Check the local-to-global feedback and residual lemmas with exact model-specific bounds."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from check_drift import ROOT, check_lean, literal

from tfcd.mesh import envelope
from tfcd.regions import kernel
from tfcd.trace import ensure


def compare():
    result = envelope()
    solvers = [kernel(i, F()) for i in range(4)]
    ds = [[F(d, s.weighted.diagonal[0]) for d in s.weighted.diagonal] for s in solvers]
    peers = [max(d[j] for d in ds) for j in [65, 66]]
    q, c, rate = map(literal, (result.weighted, result.local, result.reduced))
    checks = [
        f"example : {q} < 1 := by decide +kernel",
        f"example : TFCD.meshRate {c} = {rate} := by decide +kernel",
        f"example : {rate} ≤ 66/100 := by decide +kernel",
    ]
    for s, d in zip(solvers, ds, strict=True):
        g = s.graph
        checks.append(f"example : {literal(s.motor.c_upper)} ≤ {c} := by decide +kernel")
        # A separate reconstruction from exact binary64 ratios. No rounded grid.
        for i in range(64):
            pure = sum(F(abs(float(z))) for z in g.source[i])
            local = sum(F(abs(float(z))) * d[j + 65] for j, z in enumerate(g.r[i]))
            adjacent = sum(F(abs(float(z))) * peers[j] for j, z in enumerate(g.r[i]))
            a, b, e, out = map(literal, (pure, local, adjacent, d[1 + i]))
            checks.append(f"example : {a} + {b} + 4*{e}/256 ≤ 2*{out}*{q} := by decide +kernel")
        for j, row in enumerate(g.w):
            mass = sum(F(abs(float(z))) * d[i + 1] for i, z in enumerate(row))
            checks.append(f"example : {literal(mass)} ≤ 2*{literal(d[65 + j])}*{q} := by decide +kernel")
    info = check_lean(ROOT / "formal/Mesh.lean", checks, 4)
    ensure(
        set(info["axioms"]) == {"TFCD.mesh" + s for s in ["Row", "Global", "Refresh", "Residual"]},
        "mesh lemmas",
    )
    return dict(
        **info,
        schema="tfcd.mesh.lean.v1",
        q=str(result.weighted),
        c=str(result.reduced),
        assumptions="Supplied local Lipschitz and rounding bounds, finite maximum, fixed point and dependency tracking. Exact row sums are constructed in Python.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    out = parser.parse_args().output
    result = compare()
    if out is not None:
        with out.open("x") as f:
            print(json.dumps(result, sort_keys=True, indent=2), file=f)
    else:
        saved = json.loads((ROOT / "research/evidence/mesh-formal.json").read_bytes())
        ensure(result == saved, "changed lattice proof")
    print("Lean mesh OK", len(result["axioms"]), result["exact_equalities_and_inequalities"])


if __name__ == "__main__":
    main()
