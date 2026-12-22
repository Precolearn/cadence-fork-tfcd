"""Check abstract page limits and page boundaries against stored lengths."""

import argparse
import json
import random
import zlib
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd import page_codes
from tfcd.artifacts import digest, write
from tfcd.chronicle import _encode
from tfcd.intervals import Event
from tfcd.pages import PAGE, PackedPages, Pages, blocks, read_page
from tfcd.trace import ensure

PROOFS = [
    "fitFull",
    "fitLongest",
    "fitTails",
    "fitRepeat",
    "fitSingle",
    "pageFlag",
    "sealSmall",
    "writeWord",
    "intervalInverse",
    "prefixLength",
    "suffixOrdinal",
]


def verify():
    checks = []
    gaps = seals = cases = 0
    for k in range(11):
        deltas = [0, 1, 2, 7, 8, 127, 128, 255, 1 << 16, (1 << 41) + 127, (1 << 63) - 513]
        widths = [2 * (d + (1 << k)).bit_length() - 1 - k for d in deltas]
        checks.append(
            f"example : {deltas}.map (fun d:Nat => 2 * ((d + 2^{k}).log2 + 1) - 1 - {k}) = {widths} := by decide +kernel"
        )
        gaps += len(deltas)
    for fmt in (Pages, PackedPages):
        book = fmt()
        previous = 0
        retained = []
        rng = random.Random(212)
        source = bytearray()
        for i in range(1, PAGE * 43 + 1):
            step = (
                2
                if i <= PAGE * 33
                else rng.randrange(2, 46)
                if i <= PAGE * 40
                else rng.randrange(2, 1 << 44)
            )
            point = Event(previous + step, i % 2 if i <= PAGE * 33 else rng.randrange(8), True)
            if not source:
                source.extend(_encode(point.at))
                source.append(point.state + 8)
            else:
                source.extend(_encode((step - 2) * 16 + point.state + 8))
            previous = point.at
            before = book.dropped
            book = book.push(point)
            last = i % PAGE or PAGE
            if last == PAGE or before != book.dropped or last == 1:
                spans = list(blocks(book.data, book.size))
                sizes = [end - start for start, end, _ in spans]
                cost = sizes[-1]
                ensure(sizes[:-1] == retained[(book.dropped - before) // PAGE :], "wrong retained pages")
                payload = book.data[spans[-1][0] :]
                ensure(read_page(payload, packed=book.packed) == source, "wrong encoded page")
                checks.append(
                    f"example : TFCD.fit {4096 - cost} 31 {retained} = {sizes[:-1]} := by decide +kernel"
                )
                cases += 1
                retained = sizes[:-1]
                if last == PAGE:
                    raw = bytes(source)
                    size = len(raw)
                    smaller = len(zlib.compress(raw, level=1, wbits=-15))
                    dense = len(page_codes.compress(raw)) if book.packed else size
                    checks.append(
                        f"example : 2 + TFCD.bestCost {size} {smaller} {dense} = {cost} := by decide +kernel"
                    )
                    retained = sizes
                    seals += 1
                    source.clear()
    lean = check_lean(ROOT / "formal/Pages.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + k for k in PROOFS}, "missing page proof")
    return dict(
        **lean,
        schema="tfcd.pages-proof.v1",
        cases=cases,
        seals=seals,
        gaps=gaps,
        files={
            k: digest(ROOT / k)
            for k in ("src/tfcd/pages.py", "src/tfcd/page_codes.py", "src/tfcd/chronicle.py")
        },
        scope="Natural-number packing, suffix, simultaneous byte and count limits, and exact examples. Neither a proof of the codecs nor a proof of optimal online retention.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/pages-formal.json").read_bytes())
        ensure(all(k == "lean" or expected[k] == v for k, v in doc.items()), "page proof changed")
    print(doc["lean"], doc["cases"], doc["seals"], doc["gaps"], list(doc["axioms"]))
