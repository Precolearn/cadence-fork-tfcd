"""Finite witnesses and kernel-checked bounds for two fixed binary probes."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

PLAN = "4086fc4809e1c6f411c0194c343b9d43a6c288ac0694357973ece783c32726e7"
NAMES = [
    "threeRequired",
    "twoWorldsOneTranscript",
    "probeReceipt",
    "oddSlotsOnEvenStart",
    "probeQuota",
    "paidCycle",
    "denseReceipts",
    "lastThreeProbes",
    "oneFaultCorrect",
    "stableProbeCorrect",
    "twoFaultsCanFail",
]


def enumerate_plans():
    counts = [0] * 10
    for slots in product(range(3), repeat=9):
        budget = 9 - slots.count(2)
        if min(slots.count(0), slots.count(1)) >= 3:
            counts[budget] += 1
    require(sum(counts) > 0 and next(i for i, x in enumerate(counts) if x) == 6, "quota")
    tests = []
    timings = []
    for m in range(24):
        opportunities = [j for j in range(m, m + 24) if j % 2 and j + 4 < m + 23]
        require(len(opportunities) == 9 + m % 2, "fees")
        for r in (1, 3):
            times = [j for j in opportunities if j % 6 == r]
            require(len(times) >= 3 and times[2] + 5 <= m + 22, "incomplete schedule")
            timings.append(times[2] + 6 - m)
            tests.append(f"example : TFCD.probeStart {m} {r} = {times[0]} := by decide +kernel")
            for t in range(m + 22, m + 29):
                last = max(j for j in range(m, t - 4) if j % 6 == r)
                tests.append(f"example : TFCD.lastProbe {t} {r} = {last} := by decide +kernel")
    for x in product((False, True), repeat=3):
        word = " ".join(str(v).lower() for v in x)
        answer = str(sum(x) >= 2).lower()
        tests.append(f"example : TFCD.majorityProbe {word} = {answer} := by decide +kernel")
    return tests, dict(
        schedules=3**9, feasible_by_budget=counts, worst_inclusive_step=max(timings), minimum=min(timings)
    )


def verify():
    protocol = ROOT / "research/PROBE_CLOCK_PROTOCOL.md"
    require(sha(protocol) == PLAN, "preregistration")
    tests, enumeration = enumerate_plans()
    proof = check_lean(ROOT / "formal/ProbeClock.lean", tests, len(NAMES))
    require(set(proof["axioms"]) == {"TFCD." + name for name in NAMES}, "theorem list")
    return dict(
        **proof, **enumeration, protocol=PLAN, checker=sha(Path(__file__)), schema="tfcd.probe-clock.v1"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    fresh = verify()
    if args.output:
        require(not args.output.exists(), "existing output")
        write(args.output, fresh)
    else:
        expected = json.loads((ROOT / "research/evidence/probe-clock-formal.json").read_bytes())
        require({**fresh, "lean": expected["lean"]} == expected, "proof changes")
    print(
        "Verified probe timing",
        len(fresh["axioms"]),
        fresh["exact_equalities_and_inequalities"],
        fresh["schedules"],
    )
