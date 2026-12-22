"""Cross-check the host's filter, batch triggers and wire size with Lean."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.agent import checkpoint
from tfcd.artifacts import digest, write
from tfcd.edge import CHANGE, CHECK, FIRST, FULL, HEADER, LIMIT, ROW, byte
from tfcd.intervals import GAP, Debounce
from tfcd.trace import ensure

PROOFS = (
    "localMeaning",
    "localAfterGap",
    "localBuffered",
    "localTrigger",
    "packetLength",
    "uniquePacketLength",
    "wireBytes",
    "orderedFold",
)


def verify():
    checks = []
    filters = 0
    causes = 0
    options = [None, *range(8)]
    for stable, seen, cut in product(options, options, (False, True)):
        actual = []
        for mask in range(8):
            state, confirmed = Debounce(stable, seen).sample(mask + GAP * int(cut))
            actual.append(byte(state.stable) * 2 + int(confirmed))
            filters += 1
        checks.append(
            f"example : (List.range 8).map (fun x => let p := TFCD.localStep {byte(stable)} {byte(seen)} x {str(cut).lower()}; 2*p.1 + p.2.toNat) = {actual} := by decide +kernel"
        )
    for change, cut in ((False, False), (True, False), (False, True)):
        names = {"": 0, "segment": FIRST, "confirmed": CHANGE, "interval": FULL}
        out = [names[checkpoint(LIMIT, n + 1, change, cut)] for n in range(LIMIT)]
        causes += len(out)
        checks.append(
            f"example : (List.range 12).map (fun n => TFCD.publishCause n {str(cut).lower()} {str(change).lower()}) = {out} := by decide +kernel"
        )
    sizes = [HEADER.size + ROW.size * n + CHECK.size for n in range(LIMIT + 1)]
    checks.append(f"example : (List.range 13).map (fun n => 36+n*13+4) = {sizes} := by decide +kernel")
    lean = check_lean(ROOT / "formal/Edge.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing edge proof")
    return dict(
        **lean,
        schema="tfcd.edge-proof.v1",
        filters=filters,
        causes=causes,
        sizes=sizes,
        files={
            k: digest(ROOT / k)
            for k in (
                "src/tfcd/edge.py",
                "edge/src/lib.rs",
                "edge/src/device.rs",
                "src/tfcd/intervals.py",
                "src/tfcd/agent.py",
            )
        },
        scope="Abstract filter and ordered grouping, integer bounds and Python examples. The firmware, transport and power properties have not been verified formally.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/edge-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "edge proof changed")
    print(doc["lean"], doc["filters"], doc["causes"], list(doc["axioms"]))
