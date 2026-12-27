"""Validate matched detector inputs, storage accounting, and both local-arm ledgers."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require
from core_ablation_eval import put
from core_ablation_plan import TRACKS
from detector_audit import canonical
from learned_correction_eval import plan
from local_selection import ADAPT, ARMS
from local_selection_eval import BOOK, MAX_BYTES, MAX_CPU, MAX_ISSUED, MODES, recipe
from local_selection_scores import PEER_ACTIONS, PEER_TRIGGERS, analyze, decision

from tfcd.artifacts import digest

NAMES = [
    "dsDecode",
    "dsObserved",
    "dsInvariant",
    "dsOpposite",
    "dsFault",
    "dsMaturity",
    "dsHidden",
    "dsOneStore",
    "dsThree",
    "dsSubstantial",
    "dsVeto",
    "dsRepeated",
]
INDEX = {
    "local-selection": "dbd129e25333c1ebf6a6568a261d2bdc27533f98c88cb47e19c139fdcde2acd1",
    "local-clock": "d879ae14e693ab92ffce7d5f56e5092683645d620c9826636ac37035b1fc1f01",
    "local-allocation": "4d0b09486527345c7b4634c6ea293e5d13389d3149e5dd3443a908ae53cb9aaa",
}


def load(name):
    f = BOOK / "evidence" / (name + ".json")
    require(digest(f) == INDEX[name], "archived evidence changed: " + name)
    return json.loads(f.read_bytes())


def alignment(data):
    rows = data["events"]
    totals = data["totals"]
    require(len(rows) == 100 and totals["actions"] == MAX_ISSUED, "action population")
    checks = []
    for j, row in enumerate(rows):
        i = j % 20
        require(row["name"] == f"{TRACKS[j // 20]}/4/{i:02}", "order")
        ticks = [t + 4 for t, v in enumerate(plan(20200 + i, i % 4)) if v]
        fire = row["triggers"]
        require(row["steps"] == 680 and row["settled"] == len(ticks) == 248, "receipts")
        require(
            fire == sorted(set(fire)) and set(fire) <= set(ticks) and all(t >= 13 for t in fire),
            "trigger dates",
        )
        for cut, origins in row["origins"].items():
            require(
                all(q + 4 in ticks and q + 4 < int(cut) for q in origins) and len(origins) <= 19,
                "long origins",
            )
        x, y, z = row["pairs"].values()
        expected = row["discordant"]
        require(0 <= expected <= 248 and x + y + z == 2 * expected, "three-way disagreements")
        checks.append(f"example : {x}+{y}+{z} = 2*{expected} := by decide")
        if row["example"]:
            sample = row["example"]
            require(sample["due"] == sample["source"] + 4 and sample["due"] in ticks, "maturity")
            require(
                sample["issued"][0] != sample["issued"][1]
                and all(
                    (a == sample["label"]) == v
                    for a, v in zip(sample["issued"], sample["success"], strict=True)
                ),
                "XOR",
            )
            checks.append(f"example : {sample['source']}+4 = {sample['due']} := by decide")
    for k in (
        "distance",
        "replay",
        "comparisons",
        "steps",
        "settled",
        "reset_hidden",
        "leak_sensitive",
        "discordant",
    ):
        require(sum(r[k] for r in rows) == totals[k] > 0, "missing power or accounting: " + k)
    require(sum(len(r["triggers"]) for r in rows) == totals["triggers"], "triggers")
    for p, n in totals["disagreements"].items():
        require(n == sum(r["pairs"][p] for r in rows), "pair count")
    require(totals["steps"] == 68000 and totals["settled"] == 24800, "schedule")
    return checks


def summarize(data):
    require(data["recipe"] == recipe() and tuple(data["arms"]) == ARMS, "recipe")
    fixed, independent = [data["modes"][m] for m in MODES]
    require(fixed == independent and fixed["cells"] == canonical(data["cells"]), "mode disagreement")
    require(fixed["answers"] == PEER_ACTIONS and fixed["pulse"] == PEER_TRIGGERS, "independent audit")
    prior = json.loads((BOOK / "evidence/core-ablation.json").read_bytes())["cells"]
    examples = []
    for i, k in enumerate(TRACKS):
        cell = data["cells"][k]
        arms = cell["arms"]
        require(fixed["score"][k] == [arms[n]["correct"] for n in ARMS], "score table")
        baseline = prior[k + "/4"]["arms"]["H24"]
        require(
            baseline["rows"] == arms["H24"]["positions"] and baseline["hold"] == arms["H24"]["holds"],
            "H24 replay",
        )
        rows = data["events"][20 * i : 20 * i + 20]
        for n, m in arms.items():
            require(len(m["positions"]) == len(m["holds"]) == len(m["prefix"]) == 20, "positions")
            require(m["correct"] == sum(m["positions"]) and m["hold"] == sum(m["holds"]), "sum")
            require(
                m["min_prefix"] == min(m["prefix"]) and m["breaches"] == sum(v < -1 for v in m["prefix"]),
                "hard floor",
            )
            require(m["correct"] - arms["Fixed5"]["correct"] == m["gains"] - m["harms"], "stable harm")
            require(
                m["triggers"] == (sum(len(r["triggers"]) for r in rows) if n in ADAPT else 0),
                "coincidence",
            )
            if k != "fixed":
                r = m["recovery"]
                require(
                    r["by42"] == sum(20 <= t <= 42 for row in r["times"] for t in row)
                    and 0 <= r["maintained"] <= r["by42"] <= 80,
                    "recovery",
                )
        for label, p in cell["pairs"].items():
            a, b = label.split("-")
            require(
                p["better"] - p["worse"] == p["total"] == arms[a]["correct"] - arms[b]["correct"],
                "paired difference",
            )
            examples.append(
                f"example : {p['better']}+{arms[b]['correct']} = {p['worse']}+{arms[a]['correct']} := by decide"
            )
        for t, m in arms["Dual"]["eligible"].items():
            require(m == sum(len(r["origins"][t]) >= 5 for r in rows), "capacity to revisit")
    gates = decision(data["cells"])
    require(gates == data["verdict"] and not gates["release"], "promotion")
    return examples


def account(data, clock, allocation):
    require(
        all(
            clock[k]["mode"] == k
            and 0 < clock[k]["bytes"] <= MAX_BYTES
            and 0 < clock[k]["seconds"] <= MAX_CPU
            for k in MODES
        ),
        "per-mode budgets",
    )
    require(
        "service" in clock[MODES[0]]["clock"] and "service" not in clock[MODES[1]]["clock"],
        "detector placement",
    )
    require(
        all(
            0 < t["p50"] <= t["p99"] <= t["peak"] and 0 <= t["above8ms"] <= t["n"] == 68000
            for m in MODES
            for k in ARMS
            for t in clock[m]["clock"][k].values()
        ),
        "quantiles",
    )
    require(all(clock[MODES[1]]["clock"][k]["step"]["above8ms"] > 0 for k in ARMS), "unverified deadline")
    require(
        allocation["raw"] == clock[MODES[1]]["hashes"]["traces.gz"]
        and allocation["checker"] == digest(ROOT / "tools/local_allocation.py"),
        "allocation replay",
    )
    checks = []
    for k in ARMS:
        slots = data["slots"][k]
        a, b, c = [slots[v]["sum"] for v in ("read_short", "detector_only", "long")]
        require(a + b + c == slots["total"]["sum"] and slots["total"]["peak"] <= 24, "slots")
        require((b > 0) == (k == "Reset") and (c > 0) == (k == "Dual"), "storage partition")
        require(
            allocation["calls"][k] == (24800 if k in ADAPT else 0)
            and data["work"][k]["peak"] == 5
            and data["work"][k]["queries"] == 24800,
            "local workload",
        )
        parts = allocation["at_peak"][k]["parts"]
        require(
            allocation["joint"][k] == sum(parts.values())
            and all(v <= allocation["footprint"][k][p] for p, v in parts.items()),
            "joint vs marginal maxima",
        )
        checks.append(f"example : {a}+{b}+{c} ≤ 68000*24 := by decide")
    return checks


def verify(har=None, study=None):
    data = load("local-selection")
    clock = load("local-clock")
    measured = load("local-allocation")
    require((har is None) == (study is None), "supply both raw directory and HAR")
    if study is not None:
        current, cost = analyze(har, study)
        require(current == data and cost == clock, "raw records do not match the registered pair")
    cases = alignment(data) + summarize(data) + account(data, clock, measured)
    proof = check_lean(ROOT / "formal/DetectorSignals.lean", cases, len(NAMES))
    require(set(proof["axioms"]) == {"TFCD." + n for n in NAMES}, "unreviewed proof")
    return dict(
        **proof,
        schema="tfcd.local-selection-formal.1",
        inputs=INDEX,
        sources={
            name: digest(ROOT / "tools" / name)
            for name in (
                "local_selection_scores.py",
                "local_allocation.py",
                "check_local_selection.py",
                "core_ablation_scores.py",
                "detector_audit.py",
            )
        },
        scope="Conditional binary reconstruction, finite accounting and audit. Not hardware, real drift or independent participants.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--har", type=Path)
    p.add_argument("--study", type=Path)
    args = p.parse_args()
    result = verify(args.har, args.study)
    if args.output:
        put(args.output, result)
    else:
        old = json.loads((BOOK / "evidence/local-selection-formal.json").read_bytes())
        require({**result, "lean": old["lean"]} == old, "certificate changed")
    print(
        "Verified",
        len(NAMES),
        "detector theorems,",
        result["exact_equalities_and_inequalities"],
        "examples. Two modes, one input panel. No promotion.",
    )


if __name__ == "__main__":
    main()
