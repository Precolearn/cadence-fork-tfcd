"""How many binary strings can pass the two first-hit tests with complementary truths?"""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from recovery_hold_scores import PLAN

from tfcd.artifacts import write

THEOREMS = {
    "TFCD.prefixRange",
    "TFCD.complementCount",
    "TFCD.sameEnd",
    "TFCD.oppositeGap",
    "TFCD.earliestTwin",
    "TFCD.twinOffsets",
    "TFCD.sixOffsetsImpossible",
    "TFCD.firstTwinExample",
    "TFCD.fiveOffsetsExample",
}
SAVED = ROOT / "research/evidence/recovery-hold-formal.json"


def qualify(x):
    counts = [sum(x[i : i + 20]) for i in range(len(x) - 19)]
    return bool(counts) and min(counts) <= 1 and max(counts) >= 19


def hit_words(n):
    # Specify the positions of the two windows, their exceptional bits, and the free bits.
    require(38 <= n <= 42, "length")
    high = [(1 << 20) - 1] + [((1 << 20) - 1) ^ (1 << i) for i in range(20)]
    low = [0] + [1 << i for i in range(20)]
    mask = (1 << 20) - 1
    left = set()
    for i in range(n - 37):
        for j in range(i + 18, n - 19):
            covered = (mask << i) | (mask << j)
            spare = [k for k in range(n) if not ((covered >> k) & 1)]
            rest = [
                sum(bit << k for bit, k in zip(values, spare, strict=True))
                for values in product((0, 1), repeat=len(spare))
            ]
            for a, b in product(high, low):
                if ((a << i) ^ (b << j)) & ((mask << i) & (mask << j)):
                    continue
                pattern = (a << i) | (b << j)
                left.update(pattern | v for v in rest)
    right = {((1 << n) - 1) ^ v for v in left}
    require(not left & right, "orientations")
    return left | right


def split_count(n):
    # A high window ending no later than n-18 fits entirely in the prefix.
    # The low window lies in the suffix starting at 18. Match their overlapping bits.
    require(38 <= n <= 42, "length")
    width = n - 18
    left = set()
    for changes in range(21):
        block = tuple(int(k != changes) for k in range(20))
        for outside in product((0, 1), repeat=width - 20):
            for i in range(width - 19):
                left.add((*outside[:i], *block, *outside[i:]))
    p = Counter(x[18:] for x in left)
    s = Counter(tuple(1 - b for b in x[: width - 18]) for x in left)
    return 2 * sum(freq * s[key] for key, freq in p.items())


def evidence():
    totals = []
    for n in range(38, 43):
        count = len(hit_words(n))
        require(count == split_count(n), "two counts")
        totals.append(count)
    earliest = [now - 2 * old for now, old in zip(totals, [0, *totals[:-1]], strict=True)]
    witness = [1] * 23 + [0] * 26
    good = [s for s in range(8) if qualify(witness[s : s + 42])]
    require(
        good == list(range(5)) and sum(k << (4 - i) for i, k in enumerate(earliest)) == totals[-1],
        "starts",
    )
    return dict(by_deadline=totals, first_at_deadline=earliest, offsets=good)


def examples():
    tasks = []
    for n in [18, 19, 20, 23]:
        for t in range(30):
            score = sum(i < n for i in range(t, t + 20))
            tasks.append(
                f"example : TFCD.blockScore (fun i => decide (i < {n})) {t} = {score} := by decide +kernel"
            )
    return tasks


def verify():
    require(sha(ROOT / "research/RECOVERY_HOLD_PROTOCOL.md") == PLAN, "plan")
    tests = examples()
    out = check_lean(ROOT / "formal/RecoveryHold.lean", tests, len(THEOREMS))
    require(set(out["axioms"]) == THEOREMS, "proofs")
    return dict(
        **out,
        schema="tfcd.recovery-hold-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/recovery_hold_scores.py"),
        strings=evidence(),
        scope="Binary complementary correctness at identical actions. Lean establishes the spacing, endpoint, deadline and offset bounds. Two finite enumerations count the strings. Neither establishes a sensor or a physical truth channel.",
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
    print(
        "Verified nine recovery statements,", result["examples"], "finite scores and", result["strings"]
    )
