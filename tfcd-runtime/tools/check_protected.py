"""Check a conditional score certificate, optionally rebuilding its extrema from the memory images."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

from check_drift import ROOT, check_lean, literal

from tfcd.artifacts import digest
from tfcd.dormant import PROFILES, groups
from tfcd.lineage import Lineage, _read
from tfcd.trace import ensure

SOURCE = ROOT / "formal/Protected.lean"
FILES = ROOT / "research/evidence"


def measure(root, study):
    observations = []
    for name in PROFILES:
        before = None
        for i, row in enumerate(study["profiles"][name]["rows"]):
            path = root / name / f"{i}.mem"
            ensure(digest(path) == row["receipt"], "unexpected receipt")
            after = Lineage.restore(path.read_bytes(), name).current
            if before is not None and row["cases"]["natural"]["decision"]["accepted"]:
                for use, cache in (("practice", before.practice), ("review", before.review)):
                    x, y = _read(cache)
                    a, b = before.model.scores(x), after.model.scores(x)
                    preserved = [j for j, t in enumerate(y) if a[j].argmax() == t]
                    ensure(
                        len(preserved) > 0 and all(b[j].argmax() == y[j] for j in preserved),
                        "a remembered winner was lost",
                    )

                    def margin(m, y=y, preserved=preserved, name=name):
                        return min(
                            F(float(m[j, y[j]])) - F(float(m[j, c]))
                            for j in preserved
                            for c in range(groups(name))
                            if c != y[j]
                        )

                    h = hashlib.sha256()
                    for v in (a, b):
                        h.update(v.astype("<f8").tobytes())
                    observations.append(
                        dict(
                            profile=name,
                            stage=i,
                            role=use,
                            scores=h.hexdigest(),
                            hits=len(preserved),
                            margins=[str(margin(a)), str(margin(b))],
                        )
                    )
            before = after
    return observations


def validate(rows, study):
    expected = [
        (p, i, r)
        for p in PROFILES
        for i, row in enumerate(study["profiles"][p]["rows"])
        if i and row["cases"]["natural"]["decision"]["accepted"]
        for r in ("practice", "review")
    ]
    ensure(
        [(r["profile"], r["stage"], r["role"]) for r in rows] == expected and len(rows) > 0,
        "missing score controls",
    )
    epsilon = F(1, 10000)
    checks = []
    for row in rows:
        ensure(
            0 < row["hits"] <= (11 if row["role"] == "practice" else 5) * groups(row["profile"])
            and len(bytes.fromhex(row["scores"])) == 32,
            "invalid sample count",
        )
        a, b = map(F, row["margins"])
        for m in (a, b):
            checks.append(f"example : 2*{literal(epsilon)} < {literal(m)} := by decide +kernel")
    proof = check_lean(SOURCE, checks, 3)
    ensure(
        set(proof["axioms"]) == {"TFCD.revision" + s for s in ("Margin", "Lead", "Winner")}, "proof names"
    )
    return dict(
        **proof,
        schema="tfcd.protected.lean.v1",
        epsilon=str(epsilon),
        measurements=rows,
        preserved=sum(q["hits"] for q in rows),
        assumptions="Exact rational mixtures of the saved score vectors. The retrospective noise bound applies per score. Extraction of minima, floating point operations, unseen inputs and task semantics are outside the theorem.",
    )


def archive(root, study, record):
    ensure(measure(root, study) == record["measurements"], "changed endpoint scores or margins")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--study", type=Path, default=FILES / "protected.json")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = json.loads(args.study.read_bytes())
    if args.output:
        ensure(args.archive is not None, "new measurements require archived states")
        result = validate(measure(args.archive, doc), doc)
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(result, sort_keys=True, indent=2), file=f)
    else:
        result = json.loads((FILES / "protected-formal.json").read_bytes())
        if args.archive:
            archive(args.archive, doc, result)
        ensure(validate(result["measurements"], doc) == result, "different guarded proof")
    print("Lean revision OK", result["preserved"], result["exact_equalities_and_inequalities"])
