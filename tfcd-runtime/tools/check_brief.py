"""Connect the Lean wire model to actual native packets and host decisions."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd import brief, edge, imu
from tfcd.agent import checkpoint
from tfcd.artifacts import digest, write
from tfcd.intervals import Debounce
from tfcd.trace import ensure

PROOFS = (
    "briefFields",
    "briefUnique",
    "briefEscape",
    "briefRestores",
    "briefProgress",
    "briefCost",
    "briefVersusBatch",
)


def verify():
    checks = []
    n = 0
    initial = edge.Position(-1, 0, Debounce())
    for mask in range(8):
        device = brief.Encoder(initial)
        before = initial
        for i in range(100):
            a = 1200 if i % 2 else -1200
            v = [n for bit in (1, 2, 4) for n in (a if bit & mask else 0, 0, 1200)]
            stamp = i * 40_000_000 + int(i >= 90)
            result = device.next(imu.RECORD.pack(stamp, *v, 0))
            if not result:
                continue
            reading = brief.decode(result, before, i + 1 - 25)
            ensure(
                reading.rows[0].at_ns == stamp and reading.rows[0].activity == mask,
                "different observation",
            )
            cut = reading.cause == edge.FIRST
            flags = mask + 8 * int(cut) + 16 * int(reading.cause == edge.CHANGE)
            tag = brief.HEADER.unpack_from(result)[0]
            wide = int(len(result) == 14)
            checks.extend(
                [
                    f"example : TFCD.briefTag {flags} {reading.early} {reading.additions} {wide} = {tag} := by decide +kernel",
                    f"example : TFCD.briefTime ({before.through}) {stamp} {str(cut).lower()} = {'some ' + str(stamp) if wide else 'none'} := by decide +kernel",
                ]
            )
            before = reading.cursor
            n += 1
    ensure(n == 32, "different test length")
    for k in (1, 2, 12, 60):
        for urgent in (False, True):
            counts = [0 if checkpoint(k, i + 1, urgent, False) else i + 1 for i in range(k)]
            checks.append(
                f"example : (List.range {k}).map (fun n => (TFCD.briefCommit {k} 7 n {str(urgent).lower()}).2) = {counts} := by decide +kernel"
            )
    result = check_lean(ROOT / "formal/Brief.lean", checks, len(PROOFS))
    ensure(set(result["axioms"]) == {"TFCD." + name for name in PROOFS}, "missing proof")
    paths = (
        "brief/src/lib.rs",
        "brief/src/device.rs",
        "src/tfcd/brief.py",
        "src/tfcd/edge.py",
        "src/tfcd/agent.py",
    )
    return dict(
        **result,
        schema="tfcd.brief.proof.v1",
        observations=n,
        files={k: digest(ROOT / k) for k in paths},
        scope="Tag fields, abstract time, byte counts and uncommitted suffix. No claim on firmware correctness, deadlines or energy.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    doc = verify()
    if a.output:
        write(a.output, doc)
    else:
        prior = json.loads((ROOT / "research/evidence/brief-formal.json").read_bytes())
        ensure(all(k == "lean" or prior[k] == v for k, v in doc.items()), "different brief proof")
