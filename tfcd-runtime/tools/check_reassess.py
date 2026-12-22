"""Cross-check two-window inference and all outcomes possible in a full review."""

import argparse
import itertools
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.door_words import ALL, _masks
from tfcd.reassess import CHANGE, LIMIT, Report, Windows, open_directions
from tfcd.trace import ensure

PROOFS = ("incompatible", "preserved", "project", "witness", "exactCoverage", "reliable", "postChange")


def histories(length):
    n = 1 << length
    universe = (1 << n) - 1
    machine = Windows(universe)
    for i in range(length):
        if i < 3:
            yes = bytes([(0x55, 0x33, 0x0F)[i]]) * (n // 8)
        else:
            size = 1 << (i - 3)
            yes = (b"\xff" * size + bytes(size)) * (n // (16 * size))
        machine = machine.step(Report(universe, int.from_bytes(yes, "little")))
    # Directly enumerate two windows, allowing holes and adjacent or overlapping windows.
    valid = bytearray(n // 8)
    windows = [(7 << i) & (n - 1) for i in range(length)]
    for a, b in itertools.combinations_with_replacement(windows, 2):
        covered = a | b
        flags = covered
        while True:
            valid[flags // 8] |= 1 << (flags % 8)
            if not flags:
                break
            flags = (flags - 1) & covered
    ensure(machine.possible == int.from_bytes(valid, "little"), "different supported error sets")
    counts = [mask.bit_count() for mask in machine]
    ensure(sum(counts) == machine.possible.bit_count(), "overlapping phases on a fixed history")
    return dict(length=length, binary=n, accepted=sum(counts), groups=counts)


def variant(bits, flip):
    # Pull an earlier outcome constraint into the index of the terminal world.
    m = _masks()[1]
    for k, shift in enumerate((1, 2)):
        if flip & shift:
            bits = ((bits & m[k]) >> shift) | ((bits & ~m[k]) << shift)
    return bits


def allowed(errors):
    # An incompatible trajectory has three discrepancies at least three apart.
    # Use a different test from the incremental cooldown in the learner.
    one = [0] * 3
    two = [0] * 3
    reject = 0
    for d in errors:
        reject |= d & two[-3]
        two.append(two[-1] | (one[-3] & d))
        one.append(one[-1] | d)
    return ALL ^ reject


def boundaries(reports):
    sight = ALL
    for item in reports:
        sight &= item.seen
    wrong = [ALL ^ row.match for row in reports]
    by_code = [[variant(v, bits) for v in wrong] for bits in range(4)]
    candidates = sight & allowed(wrong)
    yield candidates
    for i in range(1, len(reports) + 1):
        for changed in by_code[1:]:
            candidates |= sight & allowed(changed[:i] + wrong[i:])
        yield candidates


def verify_trace(track, link):
    if track.pending:
        ensure(
            not track.reports and track.chart.worlds == ALL and track.dwell(link) is None,
            "premature parse",
        )
        return None
    collection = list(boundaries(track.reports))
    n = len(track.reports)
    expected = collection[min(CHANGE, n)]
    ensure(expected == track.state.possible == track.chart.worlds, "inconsistent switched worlds")
    # A transition after the final observation is free only if no previous
    # change is needed, or if an additional transition is explicitly allowed.
    extension = open_directions(expected)
    ensure(
        extension == expected | variant(expected, 1) | variant(expected, 2) | variant(expected, 3)
        and not (open_directions(collection[0]) & ~collection[-1]),
        "missing post-change alternatives",
    )
    dwell = None
    if link in track.chart.links:
        bit = _masks()[1][track.chart.links.index(link)]
        for last, current in enumerate(collection):
            if current and current & bit in (0, current):
                dwell = n - last
        ensure(not extension or 0 < (extension & bit) < extension, "extra final change identifiable")
    ensure(dwell == track.dwell(link), "incorrect dwell")
    return dwell


def short(length):
    count = 0
    for n in range(length + 1):
        for items in itertools.product(range(3), repeat=n):
            state = Windows(1)
            for x in items:
                state = state.step(Report(int(x != 2), int(x == 0)))
            wrong = [i for i, x in enumerate(items) if x == 1]
            three = any(a + 3 <= b and b + 3 <= c for a, b, c in itertools.combinations(wrong, 3))
            ensure(bool(state.possible) == (not three and 2 not in items), "invalid visibility")
            count += 1
    return count


def verify():
    checks = []
    for n in range(7):
        for bits in itertools.product((False, True), repeat=n):
            state = Windows(1)
            for b in bits:
                state = state.step(Report(1, int(not b)))
            p = state.index(1) if state.possible else 7
            x = "[" + ",".join(str(b).lower() for b in bits) + "]"
            checks.append(f"example : List.foldl TFCD.step 0 {x} = {p} := by decide +kernel")
    lean = check_lean(ROOT / "formal/Reassess.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + p for p in PROOFS}, "incorrect identities")
    return dict(
        **lean,
        schema="tfcd.reassess.proofs.v1",
        **histories(LIMIT),
        ternary=short(9),
        files={name: digest(ROOT / name) for name in ("src/tfcd/reassess.py", "tools/check_reassess.py")},
        scope="Exact error-window coverage. The visibility, direction change assumptions, grammar, correspondence and inclusion of the true path are separate conditions. No liveness claim.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        ensure(not args.output.exists(), "already exists")
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/reassess-formal.json").read_bytes())
        ensure({**doc, "lean": expected["lean"]} == expected, "proof output changed")
    print("Confirmed", len(PROOFS), doc["binary"], doc["accepted"], doc["ternary"])
