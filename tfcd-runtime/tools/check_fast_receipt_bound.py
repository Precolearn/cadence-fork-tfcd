"""Check a robust credit ledger, the query capacity and the four-slot state graph."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from fast_receipt_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.frOneSide",
    "TFCD.frMargin",
    "TFCD.frYes",
    "TFCD.frHalt",
    "TFCD.frTwo",
    "TFCD.frSplit",
    "TFCD.frStillUnknown",
    "TFCD.frCharge",
    "TFCD.frSingle",
    "TFCD.frTomorrow",
    "TFCD.frWait",
    "TFCD.frEnd",
    "TFCD.frCoarsen",
    "TFCD.frReceipt",
    "TFCD.frLast",
}
SAVED = ROOT / "research/evidence/fast-receipt-formal.json"


def closure(b, mode):
    """Check all answer paths after a first loan. Each node is sampled after free replies.

    Oldest to newest: . settled/absent, U unseen, P or N one vote, X split.
    floor is known net with every pending loan counted as lost. Values with lower
    margin >= 5 need no receipts. Their successor can stay there or dip to 4
    after a loan; exploring both is conservative. Truncating at the horizon
    only drops queries once even losing every remaining contest is affordable.
    """
    seen = set()
    queue = deque()
    stats = Counter()

    def add(floor, remaining, spent):
        if spent:
            floor += 2 * remaining.count("P")
            remaining = remaining.replace("P", ".").replace("N", ".")
        h = 2 * max(0, remaining.count("P") - 1)
        require(len(remaining) == 4 and floor + h >= -1, "floor")
        k = (min(5, floor + h) - h, remaining, spent)
        if k not in seen:
            seen.add(k)
            queue.append(k)

    def tick(floor, slots, spent, pick, saturated):
        aged = slots[1:] + ("U" if pick else ".")
        free = slots[0]
        for truth in range(1 + int(free != ".")):
            flipped = free in "PN" and truth != (free == "P")
            v = floor - int(pick) + 2 * truth
            add(v, aged, spent or flipped)
            if saturated:
                add(v + 1, aged, spent or flipped)
            stats["edges"] += 1

    def visit(floor, slots, spent, budget, saturated):
        if spent:
            floor += 2 * slots.count("P")
            slots = slots.replace("P", ".").replace("N", ".")
        minimum = floor + 2 * max(0, slots.count("P") - 1)
        maximum = floor + 2 * (4 - slots.count(".") - max(0, slots.count("N") - 1))
        cost = b - budget
        stats["peak"] = max(stats["peak"], cost)
        if maximum <= 0:
            stats["stop"] += 1
            return
        live = slots[max(0, minimum) :]
        if minimum > 0:
            if spent:
                enough = live.count("U") + live.count("X") <= minimum * (b - 1)
            elif (mode == "near" and "P" in live) or (mode == "fresh" and "P" in slots):
                enough = live.count("U") + live.count("P") + 1 <= 2 * minimum
            else:
                enough = 2 * live.count("U") + live.count("P") + live.count("N") + 1 <= minimum * (b - 2)
            if enough:
                tick(floor, slots, spent, True, saturated)
                return
        require(budget and live.strip("."), "insufficient capacity")
        ids = [j for j in range(max(0, minimum), 4) if slots[j] != "."]
        j = ids[0] if mode == "old" else ids[-1]
        if mode in ("near", "fresh"):
            j = min(ids, key=lambda a: ("UXPN".index(slots[a]), -a))
        for v in (0, 1):
            bit = "NP"[v]
            close = spent or slots[j] == bit
            after = "." if close else bit if slots[j] == "U" else "X"
            visit(
                floor + 2 * v * int(close),
                slots[:j] + after + slots[j + 1 :],
                spent or after == "X",
                budget - 1,
                saturated,
            )

    add(-1, "...U", False)
    while queue:
        credit, slots, spent = queue.popleft()
        saturated = credit + 2 * max(0, slots.count("P") - 1) >= 5
        tick(credit, slots, spent, False, saturated)
        visit(credit, slots, spent, b, saturated)
    return len(seen), dict(stats)


def examples():
    checks = []
    for p in range(5):
        for n in range(5 - p):
            for u in range(5 - p - n):
                for yes in range(p + 1):
                    for no in range(n + 1):
                        if p - yes + no > 1:
                            continue
                        for x in range(u + 1):
                            total = yes + no + x
                            checks.append(
                                f"example : ({p}:Nat)-1 ≤ {total} ∧ {total} ≤ {p}+{u}+min 1 {n} := by decide +kernel"
                            )
    for b in (3, 4, 5, 7, 9):
        for margin in range(5):
            for w in range(10):
                k = min(w, (b - 2) * margin)
                checks.append(f"example : ({k}:Nat)+2*{margin} ≤ {b}*{margin} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/FAST_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    automata = {}
    for b in (3, 4, 5, 7, 9):
        for mode in ("new", "old", "fresh") if b == 3 else ("new", "old"):
            count, stats = closure(b, mode)
            require(stats["peak"] == b, "attained cap")
            automata[mode + str(b)] = dict(states=count, **stats)
    tests = examples()
    out = check_lean(ROOT / "formal/FastReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.fast-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        graphs=automata,
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/fast_receipt_scores.py"),
        scope="One false early ballot, permission and cap arithmetic. State graph enumeration is in Python and not part of the Lean proof.",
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
    print("Verified", len(NAMES), "fast-receipt theorems,", result["examples"], "finite examples.")
