"""Review ambiguous lessons on real sequences with explicit budgets and error positions."""

import argparse
import json
import lzma
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pattern_eval as base
import scout_eval as fmt

from tfcd.artifacts import digest, write
from tfcd.pattern_review import Review
from tfcd.patterns import SHAPES, Meaning
from tfcd.trace import ensure

BUDGETS = (8, 12, 16, 24)
FLIPS = {"clean": (), "third": (3,), "first": (1,), "eighth": (8,), "two": (3, 6), "edge": (), "leg": ()}
METHODS = ("review", "triple")


def sources():
    return base.sources() | {
        k: digest(base.ROOT / k)
        for k in (
            "tools/pattern_review_eval.py",
            "src/tfcd/pattern_review.py",
            "research/PATTERN_REVIEW_PROTOCOL.md",
        )
    }


def targets(case):
    if case == "leg":
        return [0]
    return base.EDGES if case == "edge" else base.RULES


def combine(method, raw):
    if method == "review":
        return raw
    pairs = []
    for j in range(0, len(raw) - 2, 3):
        s = raw[j][0]
        answers = [y for k, y in raw[j : j + 3] if k == s]
        ensure(len(answers) == 3, "different observations in one vote")
        pairs.append((s, sum(answers) >= 2))
    return pairs


def select(first, method, case, target):
    raw = []
    while len(raw) < BUDGETS[-1]:
        pairs = combine(method, raw)
        q = Review.fit(pairs).ask(first) if method == "review" else Meaning.fit(pairs).ask(first)
        if not q:
            break
        key = q.key
        yes = bool(first[key][1][-1] & 4) if case == "leg" else bool(base.bit(key) & target)
        for _ in range(1 if method == "review" else 3):
            raw.append((key, yes ^ (len(raw) + 1 in FLIPS[case])))
    return raw


@lru_cache(maxsize=1)
def checks():
    # Direct truth tables. No recurrence, negative bit masks, or packed intersections.
    return np.array([[bool(row & base.bit(s)) for s in SHAPES] for row in base.RULES], dtype=bool)


def mask(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def independent(first, method, case, target, raw):
    table = checks()
    order = sorted(first, key=lambda key: (len(key), key))
    cols = [SHAPES.index(s) for s in order]
    for index, (s, y) in enumerate(raw, 1):
        original = bool(first[s][1][-1] & 4) if case == "leg" else bool(base.bit(s) & target)
        ensure(y is (original ^ (index in FLIPS[case])), "unexpected teacher")
    pairs = combine(method, raw)
    for pos in range(len(pairs) + 1):
        used = pairs[:pos]
        d = np.zeros(len(table), dtype=np.int32)
        for s, answer in used:
            d += table[:, SHAPES.index(s)] != answer
        exact = d == 0
        near = d <= int(method == "review")
        r = Review.fit(used)
        v = r.near if method == "review" else r.exact
        ensure((r.exact.possible, v.possible) == (mask(exact), mask(near)), "direct mismatch count")
        if v.count:
            matching = table[near]
            ensure(
                base.votes(v.possible) == (mask(matching.all(axis=0)), mask(~matching.any(axis=0))),
                "disputed reading",
            )
        if pos == len(pairs) and len(raw) == max(BUDGETS):
            break
        choice = None
        for valid in (exact, near):
            yes = table[valid].sum(axis=0)[cols]
            scores = np.minimum(yes, valid.sum() - yes)
            for k, _ in used:
                scores[order.index(k)] = 0
            if scores.max() > 0:
                choice = order[int(scores.argmax())]
                break
        ensure(
            choice == (pairs[pos][0] if pos < len(pairs) else None), "wrong question or premature stop"
        )


def score(inputs, method, case, i, target, raw, masks):
    _first, counts, legs, _ = inputs
    rows = {}
    for cap in BUDGETS:
        n = min(len(raw), cap if method == "review" else cap // 3 * 3)
        pairs = combine(method, raw[:n])
        flips = sum(1 for j in FLIPS[case] if j <= n)
        review = Review.fit(pairs)
        exact = review.exact
        tested = review.near if method == "review" else exact
        both = len({y for _, y in pairs}) == 2
        yes, no = base.votes(tested.possible) if both and tested.count else (0, 0)
        z = Counter(
            terms=1,
            queries=n,
            flips=flips,
            distinct=len(pairs),
            both=int(both),
            exact=exact.count,
            remaining=tested.count,
            resolved=int(tested.count == 1),
            conflict=int(not exact.count),
            empty=int(not tested.count),
            ambiguous=int(tested.count > 1),
            early=int(len(raw) < cap and len(raw) < 24),
            qualified=int(both and exact.count > 0),
        )
        if case == "leg":
            for k, positive in legs.items():
                tally = counts[k]
                matched = (
                    base.weighted(positive, yes) + base.weighted(tally, no) - base.weighted(positive, no)
                )
                z[k + "_right"] = matched
                z[k + "_wrong"] = base.weighted(tally, yes | no) - matched
        else:
            protected = case != "edge" and (flips <= 1 or method == "triple")
            if protected:
                ensure(tested.possible >> i & 1, "excluded true condition")
            right = (yes & target) | (no & ~target)
            wrong = (no & target) | (yes & ~target)
            if protected:
                ensure(not wrong, "false consensus")
            for k, c in counts.items():
                if k in masks:
                    z[k + "_right"] = (masks[k] & right).bit_count()
                    z[k + "_wrong"] = (masks[k] & wrong).bit_count()
                else:
                    z[k + "_right"] = base.weighted(c, right)
                    z[k + "_wrong"] = base.weighted(c, wrong) if wrong else 0
        for k in legs if case == "leg" else counts:
            for suffix in ("_wrong", "_right"):
                z["strict_" + k + suffix] = z[k + suffix] if exact.count else 0
        rows[str(cap)] = z
    return rows


def experiment(inputs, *, sink=None, stream=None, verify=False):
    first, counts, _, _ = inputs
    masks = {k: sum(base.bit(s) for s in counts[k]) for k in ("new", "whole", "not_in_pool")}
    trials = {}
    for method in METHODS:
        outcomes = {}
        for case in FLIPS:
            total = {str(k): Counter() for k in BUDGETS}
            outside = {}
            for i, target in enumerate(targets(case)):
                if stream is None:
                    raw = select(first, method, case, target)
                    sink.write(fmt.dump([method, case, i, raw]) + b"\n")
                else:
                    name, c, j, raw = json.loads(next(stream))
                    ensure((name, c, j) == (method, case, i), "archive order")
                    ensure(
                        [tuple(v) for v in raw] == select(first, method, case, target), "altered answers"
                    )
                if verify:
                    independent(first, method, case, target, raw)
                row = score(inputs, method, case, i, target, raw, masks)
                base.add(total, row)
                if case == "edge":
                    outside[str(i)] = dict(covered=target in base.RULES, tests=row)
            outcomes[case] = total
            if outside:
                outcomes["outside"] = outside
            if sink:
                z = total["24"]
                print(
                    method,
                    case,
                    z["queries"],
                    z.get("new_right"),
                    z.get("new_wrong"),
                    z["conflict"],
                    flush=True,
                )
        trials[method] = outcomes
    if stream:
        ensure(next(stream, None) is None, "surplus answers")
    return trials


def run(origin, out):
    before = sources()
    inputs = base.prepare(origin)
    out.mkdir(mode=0o700)
    with lzma.open(out / "history.xz", "xb", preset=1) as sink:
        trials = experiment(inputs, sink=sink)
    ensure(sources() == before, "changed source")
    return dict(
        schema="tfcd.patterns.review.v1",
        sources=before,
        input=digest(origin / "sequence.xz"),
        raw=digest(out / "history.xz"),
        questions=inputs[3],
        trials=trials,
    )


def audit(doc, rhythm, folder=None, origin=None, *, verify=False):
    ensure(
        doc["schema"] == "tfcd.patterns.review.v1"
        and doc["input"] == rhythm["raw"]
        and doc["sources"] == sources(),
        "review source",
    )
    trials = doc["trials"]
    ensure(set(trials) == set(METHODS), "missing control")
    for name in METHODS:
        for case, errors in FLIPS.items():
            out = trials[name][case]
            n = len(targets(case))
            previous = 0
            for cap in BUDGETS:
                z = out[str(cap)]
                ensure(
                    z["terms"] == n == z["ambiguous"] + z["empty"] + z["resolved"]
                    and 0 <= z["empty"] <= z["conflict"] <= n
                    and 0 <= z["qualified"] <= z["both"] <= n
                    and previous <= z["queries"] <= cap * n
                    and z["flips"] <= len(errors) * n
                    and z["queries"] == z["distinct"] * (3 if name == "triple" else 1)
                    and 0 <= z["exact"] <= z["remaining"] <= len(base.RULES) * n,
                    "incomplete review",
                )
                previous = z["queries"]
                for k in ("relative", "other", "pamap") if case == "leg" else base.GROUPS:
                    right, wrong = z[k + "_right"], z[k + "_wrong"]
                    ensure(
                        0 <= z["strict_" + k + "_right"] <= right
                        and 0 <= z["strict_" + k + "_wrong"] <= wrong
                        and right + wrong <= n * doc["questions"]["counts"][k],
                        "invalid test denominator",
                    )
                    if case not in ("leg", "edge") and (name == "triple" or len(errors) <= 1):
                        ensure(wrong == 0 and z["empty"] == 0, "truth not preserved")
    if folder:
        ensure(
            digest(folder / "history.xz") == doc["raw"] and fmt.read(folder / "report.json") == doc,
            "answer archive",
        )
        inputs = base.prepare(origin)
        ensure(inputs[3] == doc["questions"], "different observations")
        with lzma.open(folder / "history.xz") as stream:
            result = experiment(inputs, stream=stream, verify=verify)
        ensure(fmt.dump(result) == fmt.dump(trials), "different results")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("origin", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = run(args.origin, args.out)
    write(args.out / "report.json", report)
    audit(
        report,
        fmt.read(args.origin / "report.json"),
        args.out if args.verify else None,
        args.origin,
        verify=args.verify,
    )
    print("review complete", report["questions"]["counts"])
