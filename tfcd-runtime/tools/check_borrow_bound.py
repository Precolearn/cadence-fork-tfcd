"""Certify necessary zero borrowing weights by a nonnegative sum of no-loss constraints."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from check_borrow_table import LOCK, counts, groups, history, necessary
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = ("safeMixture", "nonposMixture", "negativeVeto", "noGainWithoutBorrow")
RESEARCH = ROOT / "research"
ORIGINAL = RESEARCH / "evidence/borrow-table.json"
SAVED = RESEARCH / "evidence/borrow-table-formal.json"


def certificate(rows, elimination):
    # Later constraints may have positive coefficients on already excluded keys.
    # Work backwards and give earlier constraints enough weight to cancel those terms.
    combined = [0] * 16
    selected = []
    for ix, removed in reversed(elimination):
        vector = rows[ix]
        require(removed and all(vector[j] < 0 for j in removed), "not a loss")
        w = max([0, *[combined[j] // (-vector[j]) + 1 for j in removed]])
        if w:
            combined = [a + w * b for a, b in zip(combined, vector, strict=True)]
            selected.append([ix, w, vector])
    killed = sorted(j for _, removed in elimination for j in removed)
    require(
        max(combined) <= 0 and [j for j, v in enumerate(combined) if v < 0] == killed, "invalid mixture"
    )
    gain = [sum(rows[i][j] for i in range(3, 128, 4)) for j in range(16)]
    bound = sum(max(0, v) for j, v in enumerate(gain) if j not in killed)
    return dict(rows=selected, combined=combined, excluded=killed, gain=gain, upper=bound)


def cases(proof, steps):
    selected = proof["rows"]
    lower = proof["combined"]
    eliminated = sorted(j for _, v in steps for j in v)
    require(len(lower) == 16 and all(isinstance(v, int) and v <= 0 for v in lower), "column signs")
    require(proof["excluded"] == eliminated == [i for i, d in enumerate(lower) if d < 0], "missing key")
    require(all(i in dict(steps) and w > 0 and len(v) == 16 for i, w, v in selected), "source rows")
    examples = []
    for j, amount in enumerate(lower):
        terms = ", ".join(f"({a[j]}, {w})" for _, w, a in selected)
        examples.append(f"example : TFCD.mixture [{terms}] = ({amount} : Int) := by decide +kernel")
    if eliminated:
        params = " ".join(f"q{j}" for j in eliminated)
        terms = " + ".join(f"({lower[j]} : Int) * (q{j} : Int)" for j in eliminated)
        total = " + ".join(f"q{j}" for j in eliminated)
        examples.append(f"example ({params} : Nat) (h : 0 ≤ {terms}) : {total} = 0 := by omega")
    # Prove the remaining payoff bound with an arbitrary common denominator.
    gain = proof["gain"]
    require(len(gain) == 16 and all(type(v) is int for v in gain), "objective")
    upper = sum(max(0, v) for j, v in enumerate(gain) if j not in eliminated)
    require(proof["upper"] == upper, "return ceiling")
    variables = " ".join(f"q{j}" for j in range(16))
    cap = " ".join(f"(m{j} : q{j} ≤ s)" for j in range(16) if gain[j] > 0 and j not in eliminated)
    restriction = " + ".join(f"({lower[j]} : Int) * (q{j} : Int)" for j in eliminated) or "(0 : Int)"
    objective = " + ".join(f"({g} : Int) * (q{j} : Int)" for j, g in enumerate(gain))
    examples.append(
        f"example (s {variables} : Nat) {cap} (h : 0 ≤ {restriction}) : {objective} ≤ ({upper} : Int) * (s : Int) := by omega"
    )
    return examples


def derive(report, archives):
    old, _ = history(archives[0])
    with gzip.open(archives[1], "rb") as f:
        fresh = f.read(19 * report["events"] + 1)
    require(
        len(fresh) == 19 * report["events"] and hashlib.sha256(fresh).hexdigest() == report["disputes"],
        "new sample",
    )
    parts = groups(old, fresh)
    output = {}
    for i, name in enumerate(("native", "dual64")):
        for j, stage in enumerate(("fit", "repeat", "new")):
            matrix, _ = counts(parts[i, j])
            steps = report["layouts"][name]["stages"][stage]["veto"]
            require(necessary(matrix) == steps, "exclusions")
            indices = [k for k in range(190) if k >= 160 or k % 5 != 4]
            records = matrix[:, indices].T.tolist()
            output[name + "/" + stage] = certificate(records, steps["eliminated"])
    return output


def check(path, archives, ref):
    require(sha(RESEARCH / "BORROW_TABLE_PROTOCOL.md") == LOCK, "design")
    report = json.loads(path.read_bytes())
    require(report["protocol"] == LOCK, "wrong report")
    proofs = derive(report, archives) if archives else ref["proofs"]
    require(len(proofs) == 6, "layout and sample coverage")
    examples = []
    for name in ("native", "dual64"):
        for stage in ("fit", "repeat", "new"):
            entry = report["layouts"][name]["stages"][stage]
            p = proofs[name + "/" + stage]
            require(
                p["upper"] == entry["veto"]["upper"]
                and sum(p["gain"]) == entry["controls"]["CH"]["summary"][2],
                "gain totals",
            )
            examples.extend(cases(p, entry["veto"]["eliminated"]))
    result = check_lean(ROOT / "formal/BorrowTable.lean", examples, len(NAMES))
    require(set(result["axioms"]) == {"TFCD." + v for v in NAMES}, "unexpected proof set")
    return dict(
        **result,
        schema="tfcd.borrow-table-formal.v1",
        protocol=LOCK,
        study=sha(path),
        checker=sha(Path(__file__)),
        proofs=proofs,
        scope="Nonnegative integer weights including rational probabilities after common scaling. Rows bind only the given fixed disagreement ledger.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ORIGINAL)
    p.add_argument("--inputs", type=Path, nargs=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output:
        require(args.inputs and not args.output.exists(), "need inputs and fresh output")
        value = check(args.report, args.inputs, None)
        write(args.output, value)
    else:
        old = json.loads(SAVED.read_bytes())
        value = check(args.report, args.inputs, old)
        require({**value, "lean": old["lean"]} == old, "bound mismatch")
    print("Verified four mixture theorems and six sets of exclusion weights.")
