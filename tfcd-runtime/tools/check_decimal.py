"""Match native nonnegative output to the rational scale-128 specification."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.decimal_input import DecimalEncoder
from tfcd.imu import RECORD
from tfcd.trace import ensure

PROOFS = (
    "nearChoice",
    "nearestGrid",
    "tiesEven",
    "decimalSafe",
    "terminalBound",
    "keepSide",
    "upperSide",
    "strictPrefix",
)


def verify():
    codec = DecimalEncoder()
    checks = []
    n = 0
    for center in (0, 1, 2, 3, 127, 128, 129, 419, 1205, 8501, 15112, 19967):
        numbers = []
        actual = []
        for diff in range(-6, 7):
            value = (2 * center + 1) * 390625 + diff
            integer, frac = divmod(value, 10**8)
            line = (
                '{"at_ns":'
                + str(n)
                + ',"torso":['
                + str(integer)
                + "."
                + str(frac).zfill(8)
                + ',0,0],"arm":[0,0,0],"leg":[0,0,0]}'
            ).encode()
            result = codec.encode(line)
            numbers.append(value * 128)
            actual.append(RECORD.unpack(result)[1])
            n += 1
        checks.append(
            f"example : {numbers}.map (fun x => TFCD.roundUpEven (x/100000000) (x%100000000) 100000000) = {actual} := by decide +kernel"
        )
    ensure(codec.recognized == n and codec.fallback == 0, "unexpected fallback in proof cases")
    lean = check_lean(ROOT / "formal/Decimal.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing rounding proof")
    return dict(
        **lean,
        schema="tfcd.decimal-proof.v1",
        cases=n,
        files={
            f: digest(ROOT / f)
            for f in (
                "src/tfcd/decimal_input.py",
                "codec/src/lib.rs",
                "codec/tfcd_decimal.h",
                "src/tfcd/imu.py",
            )
        },
        scope="Rational rounding bounds, tie parity, perturbation inequalities and intermediate ranges. Does not prove parser language, FFI or correct binary64 conversions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/decimal-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "decimal proof changed")
    print(doc["lean"], doc["cases"], list(doc["axioms"]))
