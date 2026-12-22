"""Check Lean theorems and exact equalities using the deployed founders, without extra Lean packages."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from tfcd.artifacts import DATA, digest, fixture
from tfcd.certificates import Graph, motor_2d_block_certificate, weighted_linf_certificate
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "formal/Drift.lean"
PIN = "leanprover/lean4:v4.30.0"


def literal(q):
    return f"(({q.numerator} : Rat) / {q.denominator})"


def compare():
    models, _, _ = fixture()
    checks = []
    records = []
    for i, x in enumerate(models):
        g = Graph(
            np.full((64, 4), 2.0),
            x[256:384].reshape(2, 64),
            x[384:512].reshape(2, 64).T,
            x[514:578],
            x[512:514],
        )
        block = motor_2d_block_certificate(g)
        other = weighted_linf_certificate(g)
        c = block.c_upper
        ensure(other.certified and block.certified and 100 * c <= 66, "unqualified founder")
        # Known arithmetic challenge vectors. These are not measured hardware drift bounds.
        age = i % 9
        move, drift, eta, init = F(i + 1, 2**30), F(i, 2**35), F(1, 2**42), F(1, 8)
        result = init
        for _ in range(4):
            result = block.tracking_step(result, drift, age, eta)
        estimate = block.forward_bound(move, eta)
        bias = block.fixed_shift(drift)
        a, b, d, e, u, forward, shift, last = map(
            literal, (c, move, drift, eta, init, estimate, bias, result)
        )
        checks.extend(
            [
                f"example : {a} ≤ 66/100 := by decide +kernel",
                f"example : TFCD.forward {a} {b} {e} = {forward} := by decide +kernel",
                f"example : {d} / (1 - {a}) = {shift} := by decide +kernel",
                f"example : TFCD.bound {a} ({e} + TFCD.lag {d} {age} + {shift}) {u} 4 = {last} := by decide +kernel",
            ]
        )
        records.append(
            dict(
                founder=200 + i,
                c_upper=str(c),
                q_upper=str(other.q_upper),
                age_steps=age,
                drift=str(drift),
                evaluation_error=str(eta),
                movement=str(move),
                initial_error=str(init),
                shift=str(bias),
                tracking_4=str(result),
                forward=str(estimate),
            )
        )
    return records, checks


def proof_dependencies(output, proof_count):
    proofs = {}
    for line in output.splitlines():
        match = re.fullmatch(
            r"'(TFCD\.\w+)' (?:depends on axioms: \[([^\]]+)\]|does not depend on any axioms)", line
        )
        if not match or match[1] in proofs:
            raise ValueError("unexpected proof output")
        name, items = match.groups()
        if items is not None:
            ensure(
                set(items.split(", ")) <= {"propext", "Classical.choice", "Quot.sound"},
                "unreviewed axiom",
            )
        proofs[name] = items or ""
    ensure(len(proofs) == proof_count, "unexpected number of proofs")
    return proofs


def check_lean(source, checks, proof_count):
    lean = shutil.which("lean") or shutil.which("lean.exe")
    ensure(lean, "install the pinned Lean toolchain")
    version = subprocess.run(
        [lean, "+" + PIN, "--version"],
        capture_output=True,
        text=True,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
    ).stdout.strip()
    ensure("version 4.30.0," in version, "unexpected Lean")
    original = source.read_text(encoding="utf-8")
    ensure(not re.search(r"\b(axiom|sorry|admit|native_decide)\b", original), "unchecked declaration")
    code = (
        original
        + "\nset_option maxRecDepth 8192\nset_option maxHeartbeats 2000000\n"
        + "\n".join(checks)
        + "\n"
    )
    r = subprocess.run(
        [lean, "+" + PIN, "--stdin"], input=code, capture_output=True, text=True, timeout=300
    )
    output = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "warning:" in output or "sorryAx" in output:
        raise RuntimeError(output[:1800])
    proofs = proof_dependencies(output, proof_count)
    return dict(
        lean=version,
        axioms=proofs,
        source_sha256=digest(source),
        checked_sha256=hashlib.sha256(code.encode()).hexdigest(),
        founders_sha256=digest(DATA / "models.bin"),
        exact_equalities_and_inequalities=len(checks),
    )


def run():
    records, checks = compare()
    return dict(
        **check_lean(FILE, checks, 6),
        schema="tfcd.drift.v1",
        assumptions="Rational 2D states, supplied fixed points, contraction and uniform map variation. Arithmetic example vectors only.",
        max_c=float(max(F(r["c_upper"]) for r in records)),
        founders=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    rec = run()
    with p.parse_args().output.open("x") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Lean OK", len(rec["axioms"]), rec["exact_equalities_and_inequalities"], rec["max_c"])
