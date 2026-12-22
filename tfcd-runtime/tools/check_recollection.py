"""Check previous-occurrence properties and fixed-width interval selection."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.intervals import Event
from tfcd.patterns import ALPHABET, SHAPES
from tfcd.recall import Index
from tfcd.trace import ensure


def staged(terms, cycles, cut):
    row = []
    for r in range(cycles):
        for k, word in enumerate(terms):
            substitute = tuple((i * 5 + 3 * r + k) % 8 for i in range(8))
            if row:
                offset = row[-1] - substitute[0]
                substitute = tuple((i + offset) % 8 for i in substitute)
            row.extend(substitute[ALPHABET.index(name)] for name in word[int(bool(row)) :])
    return [Event(i + 1, x, i == 0 or i == cut) for i, x in enumerate(row)]


def direct(events, words, index):
    width = 1 + sum(len(w) - 1 for w in words)
    starts = []
    for i in range(len(events) - width + 1):
        if any(h.first for h in events[i + 1 : i + width]):
            continue
        j = i
        for w in words:
            pairs = {(w[k], e.state) for k, e in enumerate(events[j : j + len(w)])}
            if len(pairs) != len(set(w)) or len(pairs) != len({s for _, s in pairs}):
                break
            j += len(w) - 1
        else:
            starts.append(i)
    report = index.locate(words)
    ensure(
        [(i, i + width) for i in starts] == list(index.instances(words)) and report.total == len(starts),
        "different starts",
    )
    return f"example : TFCD.earliest {width} 0 {starts} = {report.separate} := by decide +kernel"


def verify():
    checks = []
    for word in SHAPES:
        events = staged((word,), 4, len(word) + 1)
        checks.append(direct(events, (word,), Index.build(events)))
    group = ("ABA", "ABCA", "ABAC", "ABCDEF", "ABABABA")
    for words in product(group, repeat=2):
        for cut in (0, 1, len(words[0]) - 1):
            events = staged(words, 4, cut)
            checks.append(direct(events, words, Index.build(events)))
    proof = check_lean(ROOT / "formal/Recollection.lean", checks, 8)
    ensure(
        set(proof["axioms"])
        == {
            "TFCD.recall" + v
            for v in ("New", "Old", "Break", "Shape", "Conversely", "Attains", "Dominates", "Optimal")
        },
        "missing proof",
    )
    return dict(
        **proof,
        schema="tfcd.recollection.proof.v1",
        cases=len(checks),
        shapes=len(SHAPES),
        algorithm=digest(ROOT / "src/tfcd/recall.py"),
        assumptions="Correct local predecessor links, clause width at most the cap, sorted starts and identical widths within a query. No theorem about Python, expression parsing, reconstruction of sensor values, independent events, route choice, or meaning.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    opt = p.parse_args()
    report = verify()
    if opt.output:
        write(opt.output, report)
    else:
        saved = json.loads((ROOT / "research/evidence/recollection-formal.json").read_bytes())
        ensure(all(v == saved[k] for k, v in report.items() if k != "lean"), "proof or code changed")
    print(report["lean"], report["cases"], list(report["axioms"]))
