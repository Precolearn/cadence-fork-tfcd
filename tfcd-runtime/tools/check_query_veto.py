"""Check the first-batch obstruction directly on the signed historical ledgers and in Lean."""

import argparse
import json
from pathlib import Path

from check_borrow_table import history
from check_drift import ROOT, check_lean
from check_query_cost import prepare
from check_validity import require, sha

from tfcd.artifacts import write

RESEARCH = ROOT / "research"
REPORT = RESEARCH / "evidence/query-cost.json"
SAVED = RESEARCH / "evidence/query-tolerance-formal.json"
STUDY = "4a86da17c62c17e23e23870a1e496f1ae02209b3c127147800d31f15468ecfcd"
PLAN = "a1ecf93f6249e7323d6d03c66dc37b30365e7dd84254fe4cba625226147b224a"
NAMES = {"TFCD.singleVeto", "TFCD.queryGainCap", "TFCD.singleShortfall"}


def proof(rows):
    events = prepare(rows)
    wins = [0] * 16
    losses = [0] * 16
    groups = {}
    for i, (key, cell, world, _, _, delta, _) in enumerate(events):
        groups.setdefault((cell, world), []).append(i)
        if world == 3:
            (wins if delta > 0 else losses)[key] += 1
    aim = sum(wins) - sum(losses)
    possible = []
    for (cell, world), indices in groups.items():
        if len(indices) != 1:
            continue
        i = indices[0]
        key, _, _, _, _, d, _ = events[i]
        maximum = sum(wins) - wins[key]
        if d < 0 and maximum < aim:
            possible.append((maximum, cell, world, key, i))
    require(possible, "no single-position obstruction")
    cap, g, w, j, t = min(possible)
    return dict(
        cell=g,
        world=w,
        key=j,
        position=t,
        record=list(rows[t]),
        count=len(groups[g, w]),
        wins=wins,
        losses=losses,
        maximum=cap,
        target=aim,
    )


def examples(p, ref, arm):
    record = bytes(p["record"])
    key, g, w, _, _, d, _ = prepare([record])[0]
    require(
        record[0] == arm and 9 <= record[2] <= 32 and record[10] == record[12],
        "wrong arm, draw or outcome",
    )
    require(
        [key, g, w, d] == [p["key"], p["cell"], p["world"], -1] and p["count"] == 1,
        "wrong isolated position",
    )
    require(0 <= p["position"] < ref["events"] and ref["baseline"]["by_cell"][g][w] == -1, "wrong world")
    wins, losses = p["wins"], p["losses"]
    require(
        len(wins) == len(losses) == 16 and all(type(n) is int and n >= 0 for n in wins + losses), "counts"
    )
    require(sum(wins) + sum(losses) == ref["by_world"][3], "unreconciled opportunities")
    require(
        all(a + b <= total for a, b, total in zip(wins, losses, ref["opportunities"], strict=True)),
        "key frequency",
    )
    cap, target = p["maximum"], p["target"]
    require(cap == sum(wins) - wins[key] and cap < target, "insufficient gap")
    require(target == sum(wins) - sum(losses) == ref["baseline"]["gain"], "wrong target")
    bound = " + ".join(str(x) for k, x in enumerate(wins) if k != key)
    gain = " + ".join(f"({x} - {y} : Int)" for x, y in zip(wins, losses, strict=True))
    return [
        f"example : ({bound} : Nat) = {cap} := by decide +kernel",
        f"example : ({gain}) = {target} := by decide +kernel",
        f"example (s : Nat) (hs : 0 < s) (v : Int) (h : v ≤ {cap} * (s : Int)) : v < {target} * (s : Int) := TFCD.singleShortfall s {cap} {target} v hs (by decide) h",
    ]


def check(archive, saved):
    require(sha(REPORT) == STUDY and sha(RESEARCH / "QUERY_TOLERANCE_PROTOCOL.md") == PLAN, "source hash")
    data = json.loads(REPORT.read_bytes())
    if archive:
        raw, source = history(archive)
        require(source == data["har"], "different data")
        tape = [raw[t : t + 19] for t in range(0, len(raw), 19)]
    witnesses = {}
    cases = []
    for i, name in enumerate(("native", "dual64")):
        reference = data["layouts"][name]["fit"]
        if archive:
            rows = [r for r in tape if r[0] == i and 9 <= r[2] <= 32]
            require(len(rows) == reference["events"], "fit size")
            entry = proof(rows)
        else:
            entry = saved["witnesses"][name]
        cases.extend(examples(entry, reference, i))
        witnesses[name] = entry
    verified = check_lean(ROOT / "formal/QueryTolerance.lean", cases, 3)
    require(set(verified["axioms"]) == NAMES, "proof set")
    return dict(
        **verified,
        schema="tfcd.query-tolerance-formal.v1",
        study=STUDY,
        protocol=PLAN,
        checker=sha(Path(__file__)),
        witnesses=witnesses,
        scope="First 24 training permutations. One allowed wrong answer. The same four bits force the same choice or marginal rational probabilities. Verify the isolated position using the original disagreement ledger.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output:
        require(args.archive and not args.output.exists(), "need historical ledger and fresh output")
        write(args.output, check(args.archive, None))
    else:
        ref = json.loads(SAVED.read_bytes())
        computed = check(args.archive, ref)
        require({**computed, "lean": ref["lean"]} == ref, "veto result changed")
    print("Verified three single-error lemmas and both fit-stage bounds.")
