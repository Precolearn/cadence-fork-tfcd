"""Reconstruct the hard fallback bound and check the scope of the negative result."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from core_ablation_ceiling import founders, visibility
from core_ablation_plan import PLAN, REGISTER, previous
from core_gate import Receipt, Record, Sample, Step, Witness, admission

from tfcd.artifacts import write

NAMES = [
    "TFCD.caClock",
    "TFCD.caFresh",
    "TFCD.caFirst",
    "TFCD.caWindow",
    "TFCD.caFails",
    "TFCD.caFix",
    "TFCD.caFast",
    "TFCD.caOnlyOnce",
    "TFCD.caMiss",
    "TFCD.caSingle",
    "TFCD.caConserve",
    "TFCD.caNoCredit",
    "TFCD.caRows",
]
EVIDENCE = ROOT / "research" / "evidence"
SAVED = EVIDENCE / "core-ablation-formal.json"


def cases(panel):
    tests = []
    for record in panel["rows"]:
        for (a, b, c), ids in zip(record["windows"], record["offsets"], strict=True):
            require(len(set(ids)) == len(ids) and all(0 <= j < 62 for j in ids), "offsets")
            windows = [sum(t <= j < t + 20 for j in ids) for t in range(43)]
            require(
                a == min(windows[:23])
                and b == max(windows[22:])
                and c == sum(max(0, windows[k] - 1) for k in (22, 42)),
                "window accounting",
            )
            tests.append(f"example : TFCD.caAll {windows[:23]} = true := by decide +kernel")
    for source in (0, 1, 159, 300, 675):
        for i in range(5, 10):
            value = " ≤ " if i <= 7 else " > "
            tests.append(
                f"example : ({source + i}-{source})*1000000+10{value}8000000 := by decide +kernel"
            )
    for i in (0, 1, 113, 239, 240):
        tests.append(f"example : 2160*728+{i}*3*42 = {2160 * 728 + i * 126} := by decide +kernel")
    return tests


def collisions():
    # Fixed charged issue, two delayed ballots; mutate at most one, or
    # omit the witness. Test every possible single rotation and restart.
    histories = writes = 0
    for action, proposal, target, mode, rotation, due in product(
        range(2), range(2), range(2), range(6), range(10), range(5, 9)
    ):
        r = Record(2, owner=42)
        for t in range(10):
            if t == due:
                p = r.head.pending[0]
                primary = p.primary if mode != 4 else replace(p.primary, origin=1)
                secondary = p.verifier if mode != 5 else replace(p.verifier, origin=1)
                receipt = Receipt(
                    primary,
                    (action == target) ^ (mode == 1),
                    None if mode == 3 else Witness(secondary, target ^ (mode == 2)),
                )
            chosen = r.issue(
                Step(Sample(t, action, proposal, t == 0, rotation == t), (receipt,) if due == t else ())
            )
            state = r.resume(r.head)
            require(chosen == action and state.remaining == state.actual_advantage == 0, "credit leak")
            if t < due:
                require(state.candidate is None, "immature reply")
            if state.candidate is not None:
                require(
                    state.candidate.label == target
                    and state.candidate.generation == state.generation
                    and due <= t < 8
                    and mode == 0
                    and not (0 < rotation <= t),
                    "misattribution",
                )
        valid = mode == 0 and due < 8 and not (0 < rotation <= due)
        require(
            state.accepted == int(valid)
            and state.rejected == int(not valid)
            and state.candidate is None
            and state.invalid_batches == int(mode >= 4)
            and not state.pending,
            "one decision once",
        )
        writes += state.accepted
        histories += 1
    return dict(histories=histories, writes=writes)


def certify(report, switches):
    require(report["contract"]["prior"] == previous(), "registry")
    root = ROOT / "tools"
    for name, h in report["contract"]["code"].items():
        require(sha(root / name) == h, "sealed code")
    counts = report["manifest"]["counts"]
    require(
        counts["decisions"] == 1586718
        and counts["forks"] == 113
        and counts["with_settlement_calls"] == 1588878
        and report["queries"] == 1002240,
        "account",
    )
    require(
        len(admission(report["decision"])) == 16 and report["decision"]["promotion"] is False,
        "release not available",
    )
    for k, causes in switches.items():
        for a, v in causes.items():
            actual = report["cells"][k]["arms"][a]
            require(
                actual["switch"] == v.get("fast", 0) + v.get("slow", 0)
                and actual["from_local"] == v.get("local", 0)
                and v.get("flush", 0) == actual["at_close"],
                "switch provenance",
            )
    require(
        all(
            switches["flip/4"][arm][k] == n
            for arm, items in (("C", (15, 11, 4)), ("R", (13, 9, 3)))
            for k, n in zip(("fast", "local", "local_only"), items, strict=True)
        ),
        "trigger count",
    )
    require(
        all(v["recovery"]["maintained"] == 0 for v in report["cells"]["founders/4"]["arms"].values()),
        "recovery",
    )
    return counts


def verify():
    score = EVIDENCE / "core-ablation.json"
    switches = EVIDENCE / "core-ablation-switches.json"
    counts = certify(json.loads(score.read_bytes()), json.loads(switches.read_bytes()))
    panel = founders()
    require(
        (
            panel["too_many_errors"],
            panel["min_errors"],
            panel["mandatory_early"],
            panel["at_least_repaired"],
            panel["ambiguous"],
        )
        == (80, 2, 1451, 562, 0),
        "recovery impossibility",
    )
    bound = visibility()
    require(
        (bound["necessarily_local"], bound["possible_fast"], bound["possible_flush"]) == (2797, 1052, 2),
        "receipt visibility",
    )
    samples = cases(panel)
    proof = check_lean(ROOT / "formal/CoreAblation.lean", samples, len(NAMES))
    require(set(proof["axioms"]) == set(NAMES), "theorems")
    return dict(
        **proof,
        schema="tfcd.memory-ablation-formal.v1",
        protocol=PLAN,
        register=REGISTER,
        window_bound=panel,
        raw=sha(score),
        receipts=sha(switches),
        counts=counts,
        schedule=bound,
        faults=collisions(),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools" / "core_ablation_scores.py"),
        dependencies={
            f: sha(ROOT / "tools" / f)
            for f in (
                "core_gate.py",
                "core_ablation_ceiling.py",
                "core_ablation_book.py",
                "check_core_ablation.py",
            )
        },
        scope="Arithmetic, fixed schedules, finite votes and witness tests. No qualification of hardware, field auditors or other schedules.",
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
        require({**result, "lean": ref["lean"]} == ref, "certificate comparison")
    print(
        "Verified",
        len(NAMES),
        "theorems,",
        result["exact_equalities_and_inequalities"],
        "examples,",
        result["faults"]["histories"],
        "fault histories, 80/80 blocked by fallback.",
    )
