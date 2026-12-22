"""Check the abstract recognizer in Lean and all full-budget binary histories in Python."""

import argparse
import itertools
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.reconfirm import LIMIT, Bands
from tfcd.trace import ensure

PROOFS = (
    "joinSteps",
    "sameTail",
    "noFalseExclusion",
    "correctStep",
    "history",
    "recognized",
    "unanimous",
)


def histories(length):
    # Each bit represents one complete trace. Its index is the trace's
    # disagreement pattern with the least significant bit occurring first.
    n = 1 << length
    visible = (1 << n) - 1
    bands = Bands(visible)
    for i in range(length):
        if i < 3:
            agree = bytes([(0x55, 0x33, 0x0F)[i]]) * (n // 8)
        else:
            repeat = 1 << (i - 3)
            agree = (b"\xff" * repeat + bytes(repeat)) * (n // 16 // repeat)
        bands = bands.step(visible, int.from_bytes(agree, "little"))
    # Enumerate all legal contiguous subintervals directly, with no recurrence.
    legal = [1, 0, 0, 0, 0]
    for start in range(length):
        for size in range(1, min(3, length - start) + 1):
            sequence = ((1 << size) - 1) << start
            legal[size if start + size == length else 4] |= 1 << sequence
    ensure(tuple(legal) == tuple(bands), "different accepted histories")
    return dict(
        length=length,
        binary=n,
        accepted=bands.possible.bit_count(),
        groups=[x.bit_count() for x in bands],
    )


def short_inputs(length):
    seen = 0
    for n in range(length + 1):
        for pattern in itertools.product(range(3), repeat=n):
            running = Bands(1)
            strict = Bands(1)
            for c in pattern:
                running = running.step(int(c != 2), int(c == 0))
                strict = strict.step(int(c != 2), int(c == 0), strict=True)
            errors = [i for i, k in enumerate(pattern) if k == 1]
            bounded = not errors or errors[-1] - errors[0] + 1 == len(errors) <= 3
            ensure(
                running.possible == int(2 not in pattern and bounded)
                and strict.possible == int(not any(pattern)),
                "different hard constraint",
            )
            seen += 1
    return dict(through=length, ternary=seen)


def verify():
    checks = []
    for length in range(5):
        for items in itertools.product((False, True), repeat=length):
            bits = "".join("1" if b else "0" for b in items)
            can = bits.strip("0") in ("", "1", "11", "111")
            signal = "[" + ",".join(str(b).lower() for b in items) + "]"
            relation = "≠" if can else "="
            checks.append(f"example : TFCD.run .clean {signal} {relation} .dead := by decide +kernel")
    lean = check_lean(ROOT / "formal/Reconfirm.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + p for p in PROOFS}, "wrong proof identities")
    return dict(
        **lean,
        schema="tfcd.reconfirm.proof.v1",
        **histories(LIMIT),
        **short_inputs(9),
        files={p: digest(ROOT / p) for p in ("src/tfcd/reconfirm.py", "tools/check_reconfirm.py")},
        scope="One fixed representable interpretation with truthful visibility and at most one contiguous burst of up to three false bits. No guarantee of a decision or of robustness under a mid-check change.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    record = verify()
    if args.output:
        ensure(not args.output.exists(), "new report required")
        write(args.output, record)
    else:
        expected = json.loads((ROOT / "research/evidence/reconfirm-formal.json").read_bytes())
        ensure(
            set(expected) == set(record)
            and all(k == "lean" or expected[k] == v for k, v in record.items()),
            "changed verification",
        )
    print("Confirmed", len(PROOFS), record["binary"], record["accepted"], record["ternary"])
