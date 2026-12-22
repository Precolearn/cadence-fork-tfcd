"""Cross-check transition fields and the abstract suffix rule against Lean and actual evictions."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.chronicle import CAPACITY, Chronicle, _take
from tfcd.intervals import Event
from tfcd.trace import ensure


def verify():
    ensure(CAPACITY == 4096, "changed memory ceiling")
    checks = []
    lengths = []
    for d in (2, 9, 10, 1025, 1026, 131073, 131074, 2**52 + 3, 2**63 - 3):
        for first in (False, True):
            for state in range(8):
                log = Chronicle().push(Event(2, (state + 1) % 8, True)).push(Event(d + 2, state, first))
                encoded, after = _take(log.data, 1)
                ensure(
                    after == len(log.data) and tuple(log.events())[-1] == Event(d + 2, state, first),
                    "incorrect round trip",
                )
                checks.append(
                    f"example : TFCD.changeCode {d} {state} {str(first).lower()} = {encoded} := by decide +kernel"
                )
                if not state:
                    lengths.append(after - 1)

    for rotation in range(0, len(lengths), 3):
        costs = lengths[rotation:] + lengths[:rotation]
        for limit in (1, 4, 6, 12, 24, 50, 95, 4095):
            kept = costs.copy()
            while sum(kept) > limit:
                kept.pop(0)
            checks.append(f"example : TFCD.retain {limit} {costs} = {kept} := by decide +kernel")

    # Saturate the production log. Compare to direct suffix lengths; no smaller
    # event cap is substituted to make the stress case easier.
    log = Chronicle()
    t = 0
    labels = []
    remaining = []
    transitions = 0
    checkpoints = []
    for i in range(18000):
        d = (2, 9, 10, 1025, 1026, 131073, 131074, 2**40)[i % 8]
        t += d
        x = Event(t, i % 8, not i % 177)
        if labels:
            n = (d - 2) * 16 + 8 * x.first + x.state
            length = max(1, (n.bit_length() + 6) // 7)
            remaining.append(length)
            transitions += length
        labels.append(x)
        while transitions > 4095:
            transitions -= remaining.pop(0)
            labels.pop(0)
        log = log.push(x)
        ensure(
            len(log.data) == 1 + transitions
            and log.size == len(labels)
            and log.dropped == i + 1 - len(labels),
            "invalid truncation",
        )
        if (i + 1) % 1000 == 0:
            ensure(list(log.events()) == labels, "lost event boundary")
            checkpoints.append([log.total, log.dropped, len(log.data)])
    proof = check_lean(ROOT / "formal/Chronicle.lean", checks, 4)
    ensure(
        set(proof["axioms"])
        == {"TFCD.retainFeasible", "TFCD.retainLongest", "TFCD.retainStreaming", "TFCD.changeExact"},
        "proof names",
    )
    return dict(
        **proof,
        schema="tfcd.chronicle.proof.v1",
        cases=len(checks),
        checkpoints=checkpoints,
        algorithm=digest(ROOT / "src/tfcd/chronicle.py"),
        scope="Natural-number transition costs. One-byte oldest record with time in the header. Exact bit fields and maximal feasible suffix on append. Python exercises include decoding and evictions. No proof of varint parser, persistence, physical sensors, or implementation equivalence.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/chronicle-formal.json").read_bytes())
        ensure(all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof")
    print(report["lean"], report["cases"], list(report["axioms"]))
