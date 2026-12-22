"""Factorial replay of disputed lessons and tests of order-statistic ambiguity."""

import argparse
import json
from collections import Counter
from pathlib import Path

import challenge_eval as ch
import compare_eval as ce
import invent_eval as ie
import invent_reference as ir
import numpy as np

from tfcd import invention as iv
from tfcd.artifacts import digest
from tfcd.trace import ensure

PROTOCOL = ce.ROOT / "research/REVISIT_PROTOCOL.md"
OLD = ce.ROOT / "research/evidence/invent.json"
POLICIES = ("baseline", "repeat", "even", "both")
CASES = {
    **ie.CASES,
    "fresh": (range(116, 132), 0, 0, 0),
    "fresh-three": (range(116, 132), 2, 0, 0),
    "fresh-four": (range(116, 132), 2, 0, 0),
}
LENGTHS = ("25", "32", "28", "leg")
TESTS = tuple("28-" + k for k in ce.PLANTS)
FIELDS = (
    *ie.FIELDS,
    "repeat",
    "even",
    *(f"{k}_{z}" for k in ("28", *TESTS) for z in ("right", "wrong", "silent")),
)


def flip(y, swap):
    return (0, 2, 1)[y] if swap else y


def ask(initial, code, trial, policy, body, probes, bank, pivots):
    topic, indices, review, _, prior = initial
    s = iv.Search.begin(topic, review, policy)
    errors = prior.copy()
    ie.mask_check(s.masks, errors)
    sources = [(body, j) for j in indices] + [(probes, j) for j in review.chosen]
    first = len(iv.questions())
    start = first + len(iv.pivots())
    extra = Counter(repeat=0, even=0)
    for turn in range(iv.LIMIT):
        if s.complete:
            break
        q = s.question
        swap = 0
        if q < first:
            ensure(q not in s.chosen, "unintended duplicate")
            row, index = bank, q
        elif q < start:
            row, index = pivots, q - first
            ensure(14 <= turn < 18 and policy & 2 and index == turn - 14, "wrong parity exercise")
            extra["even"] += 1
        else:
            ensure(10 <= turn < 14 and policy & 1, "unexpected replay")
            k, swap = divmod(q - start, 2)
            row, index = sources[k]
            repeats = sum(i >= start and (i - start) // 2 == k for i in s.chosen)
            ensure(swap == (1 + repeats) % 2 and not s.masks[0], "unexpected repeated orientation")
            extra["repeat"] += 1
        if turn < 10:
            sources.append((row, index))
        pair = row.pairs[index]
        shown = s.pair(q)
        ensure(
            (shown.left, shown.right) == ((pair.right, pair.left) if swap else (pair.left, pair.right)),
            "different transfer question",
        )
        expected = flip(int(row.truth[index, code]), swap)
        mistake = (
            turn < CASES[trial][3]
            or (turn == 10 and trial in ("fresh-three", "fresh-four"))
            or (turn == 14 and trial == "fresh-four")
        )
        y = ce.respond(expected) if mistake else expected
        errors += row.scores[index] != flip(y, swap)
        s = s.accept(y)
        ie.mask_check(s.masks, errors)
    return (s.masks, list(s.chosen), s), extra


def graded(mask, targets, code):
    out = {}
    for key, m in targets.items():
        y = ie.predict(mask, m)
        truth = m.truth[:, code]
        grade = np.where(y == 3, 2, np.where(y == truth, 0, 1))
        out.setdefault(key.split("-")[0], []).append(grade)
    return {k: np.concatenate(v) for k, v in out.items()}


def transitions(first, next_):
    return {k: np.bincount(3 * first[k] + next_[k], minlength=9) for k in LENGTHS}


def columns(records):
    return {k: [s[f] for f in FIELDS] for k, s in records.items()}


def solve(previous, contrast, old, inputs, full=False):
    draw, probes, bank = ir.banks(full, True)
    even = ir.matrix(iv.pivots(), full).targets(draw)
    raw = previous["inputs"]
    ensure(draw[:16] == old["results"]["draw"] and len(set(draw)) == 32, "different sampled targets")
    keys = (*ir.NAMES, *TESTS)
    ensure(set(inputs) == set(keys), "incomplete physical tests")
    targets = {k: (inputs[k].targets(draw) if full else ir.decode(inputs[k], draw, k)) for k in keys}
    for k in ir.NAMES:
        ensure(
            (inputs[k].encode() if full else inputs[k]) == old["devices"][k],
            "changed earlier physical comparisons",
        )
    by_user = {}
    by_word = {}
    totals = {}
    shifts = {}
    log = []
    for p in range(1, 9):
        deck = ce.Deck(ce.make_body(raw["train"][p - 1]))
        body = ir.matrix([q.pair for q in deck.picks], full).targets(draw)
        targets["leg"] = ir.matrix(ce.tests(p, raw["legs"]), full).targets(draw)
        records = {}
        member = {}
        for case, (ids, _, _, _) in CASES.items():
            rows = []
            for offset, code in enumerate(ids):
                wanted = (
                    code
                    if code < 64
                    else (draw[code - ir.NEW] if code >= ir.NEW and case != "fresh-four" else None)
                )
                initial = ie.start(p, code, case, deck, body, probes, previous, contrast, CASES)
                entry = [initial[1], list(initial[2].chosen)]
                for mode, label in enumerate(POLICIES):
                    answers, count = ask(initial, code, case, mode, body, probes, bank, even)
                    metrics = ie.performance(initial, answers, code, targets, full and mode == 3, wanted)
                    metrics.update(count)
                    base = case + "-" + label
                    totals.setdefault(base, Counter()).update(metrics)
                    member.setdefault(base, Counter()).update(metrics)
                    by_word.setdefault(base, {}).setdefault(str(code), Counter()).update(metrics)
                    selected = answers[0][-1]
                    entry.extend((answers[1], f"{selected:x}"))
                    if mode == 0:
                        if case in ie.CASES:
                            prev = old["results"]["log"][p - 1][case][offset]
                            ensure(
                                entry == [*prev[:2], *prev[-2:]],
                                "new baseline does not reproduce old records",
                            )
                        grades = graded(selected, targets, code)
                    else:
                        ensure(entry[2][:10] == answers[1][:10], "early trajectories differ")
                        newgrades = graded(selected, targets, code)
                        for k, changes in transitions(grades, newgrades).items():
                            tally = shifts.setdefault(base, {})
                            tally[k] = changes + tally.get(k, 0)
                rows.append(entry)
            records[case] = rows
        by_user[str(p)] = columns(member)
        log.append(records)
        if full:
            print("complete", p, flush=True)
    for case in ie.CASES:
        before = old["results"]["totals"][case + "-active"]
        after = totals[case + "-baseline"]
        ensure(all(before[k] == after[k] for k in before), "different prior metrics")
    return dict(
        draw=draw,
        expressions=[iv.formula(i) for i in draw],
        columns=list(FIELDS),
        totals={k: dict(v) for k, v in totals.items()},
        people=by_user,
        terms={k: columns(g) for k, g in by_word.items()},
        log=log,
        shifts={k: {n: z.reshape(3, 3).tolist() for n, z in v.items()} for k, v in shifts.items()},
    )


def header():
    return dict(
        schema="tfcd.revisit.v1",
        protocol=digest(PROTOCOL),
        earlier=digest(OLD),
        policies=[iv.stamp(i) for i in range(4)],
        physical_authority=False,
    )


def audit(report, previous, contrast, old):
    ensure(
        report["header"] == header() and set(report["additional"]) == set(TESTS),
        "unexpected revisit trial",
    )
    ensure(
        report["results"] == solve(previous, contrast, old, {**old["devices"], **report["additional"]}),
        "replay or counts changed",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--compare", type=Path, default=ch.PREVIOUS)
    p.add_argument("--contrast", type=Path, default=ie.LAST)
    p.add_argument("--invent", type=Path, default=OLD)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for a, b in ((args.compare, ch.PREVIOUS), (args.contrast, ie.LAST), (args.invent, OLD)):
        ensure(digest(a) == digest(b), "previous experiment changed")
    previous, contrast, old = [
        json.loads(x.read_bytes()) for x in (args.compare, args.contrast, args.invent)
    ]
    raw = ir.recorded(args.data, previous, True)
    solved = solve(previous, contrast, old, raw, True)
    result = dict(header=header(), additional={k: raw[k].encode() for k in TESTS}, results=solved)
    for k, v in solved["totals"].items():
        print(
            k,
            *[
                v[x]
                for x in (
                    "extra",
                    "repeat",
                    "even",
                    "empty",
                    "25_right",
                    "25_wrong",
                    "32_right",
                    "32_wrong",
                    "28_right",
                    "28_wrong",
                    "leg_right",
                    "leg_wrong",
                )
            ],
            flush=True,
        )
    audit(result, previous, contrast, old)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False, sort_keys=True), file=f)


if __name__ == "__main__":
    main()
