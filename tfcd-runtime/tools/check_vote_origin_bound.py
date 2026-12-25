"""Check exact score identities before looking for divergences in native runs."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

PLAN = "cb96e85ad72d9c9b4f9c8d8fd9843edd25d9f9a167186b8da30ca660b3ea7fb9"
NAMES = ("oneGap", "allGaps", "sameFixedChoice", "centerBalanced", "centerUnique", "absoluteTestDiffers")


def integer_scores(events):
    result = {mode: [0, 0] for mode in ("signed", "positive", "negative", "center")}
    for a, hit, w in events:
        truth = a if hit else 1 - a
        result["signed"][a] += 2 * w if hit else -2 * w
        result["positive"][truth] += 2 * w
        result["negative"][1 - truth] -= 2 * w
        result["center"][truth] += w
        result["center"][1 - truth] -= w
    return result


def enumerate_votes():
    examples = []
    options = list(product((0, 1), (0, 1), range(5)))
    tested = 0
    changed = 0
    for n in range(4):
        for xs in product(options, repeat=n):
            scores = integer_scores(xs)
            gaps = {v - u for u, v in scores.values()}
            require(len(gaps) == 1 and sum(scores["center"]) == 0, "difference or sum")
            chosen = int(next(iter(gaps)) > 0)
            if (scores["signed"][chosen] < -2) != (scores["center"][chosen] < -2):
                changed += 1
            if n == 1:
                ((a, hit, w),) = xs
                args = f"{str(bool(a)).lower()} {str(bool(hit)).lower()} {w}"
                for mode, (u, v) in scores.items():
                    examples.append(
                        f"example : TFCD.score .{mode} {args} = ({u}, {v}) := by decide +kernel"
                    )
            tested += 1
    return tested, changed, examples


def verify():
    require(sha(ROOT / "research/VOTE_ORIGIN_PROTOCOL.md") == PLAN, "changed design")
    count, changed, examples = enumerate_votes()
    proof = check_lean(ROOT / "formal/VoteOrigin.lean", examples, len(NAMES))
    require(set(proof["axioms"]) == {"TFCD." + s for s in NAMES}, "identities")
    return dict(
        **proof,
        protocol=PLAN,
        checker=sha(Path(__file__)),
        schema="tfcd.vote-origin-formal.v1",
        weight_units=[0, 1, 2, 3, 4],
        histories=count,
        distinct_success_flags=changed,
        scope="Exact integer tallies for a fixed neighborhood and complementary action outcomes. No claim about floating point or subsequent neighborhoods.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = verify()
    if args.output:
        require(not args.output.exists(), "existing output")
        write(args.output, result)
    else:
        ref = json.loads((ROOT / "research/evidence/vote-origin-formal.json").read_bytes())
        require({**result, "lean": ref["lean"]} == ref, "formal record")
    print(
        "Verified",
        len(NAMES),
        "score identities,",
        result["histories"],
        "histories,",
        result["distinct_success_flags"],
        "different flags",
    )
