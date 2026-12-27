"""Cross-check support without square roots or an assumption about nearest-neighbour weights."""

import argparse
import json
import struct
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from check_drift import ROOT, check_lean
from check_validity import require
from core_ablation_ceiling import nearest, units
from learned_correction_eval import plan
from read_support import score

from tfcd.artifacts import DATA, SOURCES, digest

NAMES = [
    "rsVoteZero",
    "rsVoteOne",
    "rsSubset",
    "rsCollision",
    "rsGap",
    "rsAtMostTwo",
    "rsExtremes",
    "rsMinimum",
    "rsNewest",
    "rsOneChange",
]
BOOK = ROOT / "research/evidence"
PROTOCOL = "b478df120bdc7453b5852c35cb7eaef422f95bef4a23932776583bad14bc4397"
COST = "350ec54943724ea2522204acb790c4315b8b20aafb9e91037d040125cb8e03b0"
CUTS = (160, 300, 420, 560)


def integral(row):
    # Exact binary64 inputs have power-of-two denominators. Positive scaling
    # of one direction changes neither its cosine nor its rank.
    bits = [f.as_integer_ratio() for f in row]
    scale = max(den for _, den in bits)
    return tuple(num * (scale // den) for num, den in bits)


def squared(a):
    return sum(v * v for v in a)


def order(vectors, lengths, t, slots):
    norms = []
    for j in slots:
        dot = sum(a * b for a, b in zip(vectors[t], vectors[j], strict=True))
        if dot > 0 and 100 * dot * dot > 49 * lengths[t] * lengths[j]:
            norms.append((Fraction(dot * dot, lengths[j]), j))
    return [j for _, j in sorted(norms, key=lambda kv: -kv[0])]


def bound(errors):
    # Find the earliest bad window and independently enumerate every feasible
    # subset of up to two unavoidable mistakes to keep. Three need 41 positions.
    windows = [set(range(j, j + 20)) for j in range(43)]
    active = [t for t in errors if t >= 22]
    early = any(len(w.intersection(errors)) <= 1 for w in windows[:23])
    bad = next((j for j, w in enumerate(windows) if j >= 22 and len(w.intersection(errors)) > 1), None)
    kept = max(
        len(t)
        for n in range(3)
        for t in combinations(active, n)
        if all(len(w.intersection(t)) <= 1 for w in windows[22:])
    )
    return dict(
        offsets=errors,
        first_possible=early,
        required_blocked=bad is not None,
        repairs=len(active) - kept,
        witness=[] if bad is None else [bad, *sorted(windows[bad].intersection(errors))[:2]],
    )


def verify_exact(raw, doc):
    require(len(raw) == 20 * 680 * 5 * 8 and len(doc["rows"]) == 80, "inputs")
    accounted = [0] * 4
    tick_count = 0
    longest = 0
    for i in range(20):
        start = i * 680 * 40
        x = [integral(struct.unpack_from("<4d", raw, start + 32 * t)) for t in range(680)]
        n = list(map(squared, x))
        y = struct.unpack_from("<680Q", raw, start + 680 * 32)
        require(
            all(
                y[t] == int((v[1] > v[0]) != (160 <= t < 300 or 420 <= t < 560)) for t, v in enumerate(x)
            ),
            "orientation",
        )
        paid = [j for j, flag in enumerate(plan(20200 + i, i % 4)) if flag]
        raw64 = np.frombuffer(raw, "<f8", count=680 * 4, offset=start).reshape(680, 4)
        ids, _ = nearest(raw64, np.asarray(paid), 4, 24)
        floats = units(raw64)
        for k, s in enumerate(CUTS):
            r = doc["rows"][4 * i + k]
            require((r["i"], r["cut"]) == (i, s), "order")
            given = set(r["given"]["offsets"])
            three, ring = [], []
            for dt in range(62):
                t = s + dt
                if t - 6 in paid or t - 7 in paid:
                    require(dt not in given, "unexpected compulsory error")
                    continue
                # First use of source j is j+5. Recreate the physical cyclic slots.
                total = bisect_right(paid, t - 5)
                recent = range(total - 24, total)
                slots = [paid[j] for j in sorted(recent, key=lambda v: v % 24)]
                require(total >= 24 and min(slots) >= t - 100 and max(slots) <= t - 5, "retention")
                longest = max(longest, t - min(slots))
                eligible = order(x, n, t, slots)
                require(len(eligible) >= 3, "empty or short support")
                approx = [j for j in slots if sum(floats[t] * floats[j]) > 0.7]
                require(
                    set(eligible) == set(approx) and eligible[:3] == ids[t].tolist(),
                    "binary64 support or order",
                )
                tick_count += 1
                for j in eligible:
                    require((x[t][1] > x[t][0]) == (x[j][1] > x[j][0]), "opposing direction")
                    require((y[j] == y[t]) == (j >= s), "more than one past rule")
                hit3 = any(y[j] == y[t] for j in eligible[:3])
                hit = any(y[j] == y[t] for j in eligible)
                require(hit == (y[max(eligible)] == y[t]), "newest source counterexample")
                if not hit3:
                    three.append(dt)
                if not hit:
                    ring.append(dt)
                if dt < 42 and dt in given:
                    slot = 0 if hit3 else 1 if hit else 2 if max(slots) >= s else 3
                    accounted[slot] += 1
            for name, errors in (("given", sorted(given)), ("three", three), ("ring", ring)):
                require(bound(errors) == r[name], "exact witness or coverage changed")
    require(
        tick_count == doc["nonempty"] and sum(accounted) == doc["totals"]["given"]["errors_42"],
        "coverage",
    )
    return dict(records=tick_count, max_age=longest, causes_42=accounted)


def claims(doc):
    tests = []
    for row in doc["rows"]:
        for name in ("given", "three", "ring"):
            group = row[name]
            if group["witness"]:
                s, a, b = group["witness"]
                tests.append(
                    f"example : 22 ≤ {s} ∧ {s} ≤ 42 ∧ {s} ≤ {a} ∧ {a} < {b} ∧ {b} < {s}+20 := by decide"
                )
            xs = [j for j in group["offsets"] if j >= 22]
            saved = str(len(xs)) if len(xs) <= 1 else f"(if {xs[0]}+20 ≤ {xs[-1]} then 2 else 1)"
            tests.append(f"example : {len(xs)} - {saved} = {group['repairs']} := by decide")
    return tests


def verify():
    path = BOOK / "read-support.json"
    require(digest(ROOT / "research/READ_SUPPORT_PROTOCOL.md") == PROTOCOL, "protocol")
    require(digest(path) == COST, "score digest")
    doc = score()
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(encoded + b"\n" == path.read_bytes(), "finite evidence")
    exact = verify_exact((DATA / "inputs.bin").read_bytes(), doc)
    checks = claims(doc)
    proof = check_lean(ROOT / "formal/ReadSupport.lean", checks, len(NAMES))
    require(set(proof["axioms"]) == {"TFCD." + v for v in NAMES}, "claims")
    return dict(
        **proof,
        **exact,
        schema="tfcd.read-support-formal.1",
        protocol=PROTOCOL,
        scores=COST,
        data=SOURCES["inputs.bin"],
        sources={
            name: digest(ROOT / "tools" / name)
            for name in (
                "check_read_support.py",
                "read_support.py",
                "core_ablation_ceiling.py",
                "learned_correction_eval.py",
            )
        },
        scope="Finite evidence and conditional arithmetic only. No online action or field claim.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    target = cli.parse_args().output
    result = verify()
    if target:
        with target.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
    else:
        old = json.loads((BOOK / "read-support-formal.json").read_bytes())
        require({**result, "lean": old["lean"]} == old, "changed support certificate")
    print(
        "Verified",
        result["records"],
        "support sets,",
        len(NAMES),
        "theorems,",
        result["exact_equalities_and_inequalities"],
        "examples. Causes in 42 steps:",
        result["causes_42"],
    )


if __name__ == "__main__":
    main()
