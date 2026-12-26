"""Check a ternary signed sum on the binary64 grid."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from local_sign_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lsRange",
    "TFCD.lsCutoff",
    "TFCD.lsOne",
    "TFCD.lsSwitch",
    "TFCD.lsBound",
    "TFCD.lsPrefixes",
    "TFCD.lsPermute",
    "TFCD.lsReissue",
    "TFCD.lsTie",
    "TFCD.lsSign",
    "TFCD.lsFourth",
}
SAVED = ROOT / "research/evidence/local-sign-formal.json"


def examples():
    checks = []
    cut = int(0.7 * 2**53)
    for w in [
        (0, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
        (3, 1, 1),
        tuple(int(v * 2**53) - cut for v in (0.705, 0.703, 0.702)),
        (int(1.001 * 2**53) - cut,) * 3,
    ]:
        for mask in range(8):
            signed = [d if mask >> i & 1 else -d for i, d in enumerate(w)]
            pick = str(sum(signed) > 0).lower()
            for action in range(8):
                terms = []
                for i, d in enumerate(w):
                    a = action >> i & 1
                    y = mask >> i & 1
                    terms.append(
                        f"(TFCD.lsWeight {d + cut} {str(bool(a)).lower()} {str(y == a).lower()})"
                    )
                checks.append(f"example : TFCD.lsPick {' '.join(terms)} = {pick} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LOCAL_SIGN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LocalSign.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.local-sign-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/local_sign_scores.py"),
        scope="Signed integer offsets, all three partial sums and honest binary reissuance. Does not formalize floating-point normalization, inner products, Rust or timing.",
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
    print("Verified", len(NAMES), "local-sign theorems,", result["examples"], "finite examples.")
