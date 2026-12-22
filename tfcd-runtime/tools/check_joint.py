"""Check the allocation, learned edges and Boolean tables against an independent Lean description."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.joint import VISIBLE, Joint, Schedule
from tfcd.joint_rules import Relation, dependencies
from tfcd.joint_stream import reading
from tfcd.trace import ensure


def verify():
    tests = []
    for i, table in product(range(3), range(16)):
        learner = Relation()
        a, b = [j for j in range(3) if j != i]
        for t in range(8):
            k = t % 4
            y = (table >> k) & 1
            full = (k & 1) << a | (k >> 1) << b | y << i
            learner.update(i, full, t + 1)
        ensure(learner.code == table, "exact table failed")
        for k, w in enumerate(learner.rows):
            ensure(w is not None and w.first == k + 1 and w.recent == k + 5, "unsubstantiated cell")
            tests.append(f"example : TFCD.output {table} {k} = {w.outcome} := by decide +kernel")
        dep = dependencies(i, learner.code)
        for j, flip in ((a, 1), (b, 2)):
            active = str(bool(dep >> j & 1)).lower()
            tests.append(f"example : TFCD.varying {table} {flip} = {active} := by decide +kernel")

    for target in range(3):
        schedule = Schedule()
        solo = schedule.request(tuple(2048 if j == target else 0 for j in range(3)))
        ensure(solo.kind == "single" and VISIBLE[solo.mask] == (target,), "wrong first request")
        schedule.commit(solo)
        both = schedule.request((7, 3, 9))
        ensure(both.mask == 7, "expected three sites")
        schedule.commit(both)
        last = schedule.request((3, 3, 3))
        ensure(last.mask == 7 ^ solo.mask, "wrong compensation")
        schedule.commit(last)
        for i in range(3):
            tests.append(
                f"example : TFCD.triadVisits {target} {i} = {schedule.seen(i)} := by decide +kernel"
            )

    for method in ("pairs", "fixed"):
        g = Joint(Schedule(method))
        costs = []
        for j in range(3):
            req = g.request()
            g.receive(reading(req.mask, j), gap=j == 0)
            costs.append(req.mask.bit_count())
        audit = str(method == "fixed").lower()
        for n in range(4):
            tests.append(
                f"example : ((TFCD.cost {audit}).take {n}).sum = {sum(costs[:n])} := by decide +kernel"
            )

    for a, b in product(range(4), repeat=2):
        positions = []
        s = Schedule()
        for _ in range(48):
            s.commit(s.request((1, 1, 1)))
        for t in range(24):
            wanted = (a, b)[t // 12]
            risk = (1, 1, 1) if (t % 12) // 3 == wanted else (2020, 2018, 2016)
            req = s.request(risk)
            if req.kind == "joint":
                positions.append(t + 1)
            s.commit(req)
        ensure(
            positions == [3 * a + 2, 14 + 3 * b] and positions[1] - positions[0] <= 21,
            "uncovered joint slot",
        )
        distance = 12 + 3 * b - 3 * a
        tests.append(f"example : 3 ≤ ({distance} : Nat) ∧ {distance} ≤ 21 := by decide +kernel")
    proof = check_lean(ROOT / "formal/Joint.lean", tests, 7)
    names = {
        "perChannel",
        "budgetPrefix",
        "exhaustiveLaw",
        "omitSecond",
        "forcedBit",
        "jointConflict",
        "auditGap",
    }
    ensure(set(proof["axioms"]) == {"TFCD." + n for n in names}, "missing joint proof")
    return dict(
        **proof,
        schema="tfcd.joint.proof.v1",
        cases=len(tests),
        files={f: digest(ROOT / "src/tfcd" / f) for f in ("joint.py", "joint_rules.py")},
        scope="Three-sample budget, bounded gap between scheduled joint observations, deterministic coverage, redundant input, forced bit and incompatible hypotheses. Reliable observations and a fixed world for the coverage theorem. No proof of implementation, stochastic accuracy or hardware saving.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify()
    if args.output:
        write(args.output, result)
    else:
        recorded = json.loads((ROOT / "research/evidence/joint-formal.json").read_bytes())
        ensure(all(k == "lean" or recorded[k] == v for k, v in result.items()), "changed proof")
    print(result["lean"], result["cases"], list(result["axioms"]))
