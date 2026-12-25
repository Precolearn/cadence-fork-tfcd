"""Check finite conditional crossing counts and the increase from one inverted observation."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from frozen_alarm_eval import PLAN
from frozen_alarm_scores import LOTS

from tfcd.artifacts import write

NAMES = {
    "TFCD." + name
    for name in ["fairStep", "crossingBound", "fivePercent", "continued", "oneFault", "protectedTrigger"]
}
SAVED = ROOT / "research/evidence/frozen-alarm-formal.json"


def active(bits):
    balance = 0
    power = 1
    for error in bits:
        balance = (balance + power) * (4 if error else 1)
        power *= 2
    return balance


def examples():
    cases = []
    for n in range(7):
        for bits in product((False, True), repeat=n):
            raw = str(list(bits)).lower()
            cases.append(f"example : TFCD.run 0 1 {raw} = {active(bits)} := by decide +kernel")
    for n in range(1, 6):
        for threshold in (n, 2 * n, 3 * n):
            passed = 0
            for draws in product(range(3), repeat=n):
                path = [x == 0 for x in draws]
                if any(active(path[:j]) + (n - j) * 2**j >= threshold * 2**j for j in range(n + 1)):
                    passed += 1
            cases.append(
                f"example : TFCD.mass (fun _ => 1) 3 {threshold} [] 0 1 {n} = {passed} := by decide +kernel"
            )
    return cases


def verify():
    require(sha(ROOT / "research/FROZEN_ALARM_PROTOCOL.md") == PLAN and LOTS == 87, "design")
    tests = examples()
    out = check_lean(ROOT / "formal/FrozenAlarm.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.frozen-alarm-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/frozen_alarm_scores.py"),
        scope="Finite tree with a fixed reference and at most one third misses conditionally at every node. One altered multiplier after calibration costs at most a factor of four. No guarantee of calibration, stationarity, or action utility.",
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
        expected = json.loads(SAVED.read_bytes())
        require({**result, "lean": expected["lean"]} == expected, "formal comparison")
    print("Verified six alarm theorems and", result["examples"], "finite cases.")
