"""Recover conflicting comparative terms by synthesizing and checking short programs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import challenge_eval as ch
import compare_eval as ce
import contrast_eval as co
import invent_reference as ir
import numpy as np

from tfcd import invention as iv
from tfcd.artifacts import digest
from tfcd.challenges import Challenge
from tfcd.comparisons import Comparisons, Deck
from tfcd.trace import ensure

PAPER = ce.ROOT / "research/INVENTION_PROTOCOL.md"
LAST = ce.ROOT / "research/evidence/contrast.json"
CASES = {
    "outside": (range(64, 68), 0, 0, 0),
    "new": (range(68, 76), 0, 0, 0),
    "unfamiliar": (range(76, 92), 0, 0, 0),
    "three": (range(64), 2, 1, 0),
    "draw": (range(100, 116), 0, 0, 0),
    "draw-three": (range(100, 116), 2, 0, 1),
    "other": (range(92, 100), 0, 0, 0),
}
BASES = ("expand", "uniform", "active")
FIELDS = (
    "terms",
    "initial",
    "review",
    "extra",
    "empty",
    "single",
    "multi",
    "strict",
    "covered",
    "remaining",
    *(f"{a}_{b}" for a in ("leg", "25", "32", *ir.NAMES) for b in ("right", "wrong", "silent")),
)


def mask_check(result, errors):
    ensure(result == tuple(ir.within(errors <= k) for k in range(4)), "wrong tolerance set")


def predict(mask, matrix):
    if not mask:
        return np.full(len(matrix.scores), 3, dtype=np.uint8)
    out = matrix.scores[:, list(iv.indices(mask))]
    return np.where((out == out[:, 0:1]).all(axis=1), out[:, 0], 3).astype(np.uint8)


def start(person, code, trial, deck, body, probes, previous, contrast, cases=CASES):
    ids, first, late, _ = cases[trial]
    task = f"active-{first}" if first else "unrepresented"
    if code < 64:
        asked = previous["log"][person - 1][task]["transcripts"][code][0]
    else:
        asked, _ = ce.learn(deck, body.truth, person, code, task)
    topic = ce.replay(deck, body.truth, code, task, asked)
    errors = np.zeros(iv.SIZE, dtype=np.int16)
    for i, e in zip(asked, topic.history, strict=True):
        errors += body.scores[i] != e.answer
    review = Challenge.from_topic(topic, ())
    while not review.complete:
        j = review.question
        y = int(probes.truth[j, code])
        answer = ce.respond(y) if len(review.answers) < late else y
        errors += probes.scores[j] != answer
        review = review.accept(answer)
    if trial in co.CASES:
        past = contrast["results"]["log"][person - 1][trial][ids.index(code)]
        ensure(
            [len(asked), list(review.chosen), f"{review.state.twice:016x}"] == [past[0], *past[-2:]],
            "different earlier review",
        )
    searched = iv.Search.begin(topic, review)
    mask_check(searched.masks, errors)
    ensure(ir.within(errors[:64] <= 2) == review.state.twice, "changed review survivors")
    return topic, asked, review, searched, errors


def explore(person, code, strategy, initial, exercises_table, mislead):
    _, _, _, searched, err = initial
    errors = err.copy()
    masks = searched.masks
    questions = []
    if strategy == "expand":
        return masks, questions, None
    if strategy == "uniform":
        random = np.random.default_rng([25241, person, code, mislead])
        options = list(random.permutation(len(iv.questions())))
        options = [int(j) for j in options if j not in searched.excluded]
    for turn in range(iv.LIMIT):
        if not masks[-1]:
            break
        j = searched.question if strategy == "active" else options[turn]
        ensure(j not in questions and j not in searched.excluded, "duplicate question")
        expected = int(exercises_table.truth[j, code])
        response = ce.respond(expected) if turn < mislead else expected
        errors += exercises_table.scores[j] != response
        questions.append(j)
        if strategy == "active":
            searched = searched.accept(response)
            masks = searched.masks
        else:
            masks = iv.update(masks, iv.table()[j][response])
        mask_check(masks, errors)
    ensure(len(questions) == iv.LIMIT or not masks[-1], "premature adoption")
    return masks, questions, searched if strategy == "active" else None


def performance(initial, answers, code, test, actual, wanted):
    topic, asked, review, _, _ = initial
    masks, new, search = answers
    mask = masks[-1]
    n = mask.bit_count()
    out = Counter(
        dict(
            terms=1,
            initial=len(asked),
            review=len(review.chosen),
            extra=len(new),
            empty=int(n == 0),
            single=int(n == 1),
            multi=int(n > 1),
            remaining=n,
            strict=int(bool(masks[0])),
            covered=int(bool(n)),
        )
    )
    if wanted is not None:
        ensure(mask & (1 << wanted), "reference program disappeared")
    book = None
    if actual and search is not None and new:
        checks = {"詞": review.answers} if review.answers else {}
        book = Comparisons({"詞": topic}, checks, True, {"詞": search.answers}, search.policy)
        book = Comparisons.read(json.loads(json.dumps(book.pack())))
        ensure(book.searches["詞"] == search, "question order changed after recovery")
    for source, item in test.items():
        pred = predict(mask, item)
        if book:
            ce.transfer(book, ["詞"], item.pairs, pred)
        right, wrong, silent = ce.counts(item.truth[:, code], pred)
        if wanted is not None:
            ensure(not wrong, "contradiction in the guaranteed set")
        for name, ct in zip(("right", "wrong", "silent"), (right, wrong, silent), strict=True):
            out[source + "_" + name] = ct
            if source != "leg":
                out[source[:2] + "_" + name] += ct
    return out


def columns(source):
    return {k: [counts[x] for x in FIELDS] for k, counts in source.items()}


def solve(previous, contrast, inputs, full=False):
    draw, probes, bank = ir.banks(full)
    ensure(set(inputs) == set(ir.NAMES), "bad physical dataset coverage")
    test = {
        key: (inputs[key].targets(draw) if full else ir.decode(inputs[key], draw, key))
        for key in ir.NAMES
    }
    old, _ = ce.labels(previous["inputs"])
    for k in ce.PLANTS:
        labels = test["25-" + k].truth
        ensure(
            np.array_equal(labels[:, :68], old[k])
            and np.array_equal(labels[:, 76:92], contrast["held"][k]),
            "old apparatus changed",
        )
    data = previous["inputs"]
    combined = {}
    people = {}
    terms = {}
    log = []
    for p in range(1, 9):
        deck = Deck(ce.make_body(data["train"][p - 1]))
        body = ir.matrix([q.pair for q in deck.picks], full).targets(draw)
        test["leg"] = ir.matrix(ce.tests(p, data["legs"]), full).targets(draw)
        scores = {}
        history = {}
        for case, (ids, _, _, mislead) in CASES.items():
            responses = []
            for code in ids:
                initial = start(p, code, case, deck, body, probes, previous, contrast)
                _, asked, review, _, _ = initial
                entry = [asked, list(review.chosen)]
                wanted = code if code < 64 else (draw[code - ir.NEW] if code >= ir.NEW else None)
                for strategy in BASES:
                    ans = explore(p, code, strategy, initial, bank, mislead)
                    result = performance(initial, ans, code, test, full, wanted)
                    key = case + "-" + strategy
                    combined.setdefault(key, Counter()).update(result)
                    scores.setdefault(key, Counter()).update(result)
                    terms.setdefault(key, {}).setdefault(str(code), Counter()).update(result)
                    entry.extend((ans[1], f"{ans[0][-1]:x}"))
                responses.append(entry)
            history[case] = responses
        log.append(history)
        people[str(p)] = columns(scores)
        if full:
            print("participant", p, flush=True)
    return dict(
        draw=draw,
        expressions=[iv.formula(i) for i in draw],
        columns=list(FIELDS),
        totals={k: dict(v) for k, v in combined.items()},
        people=people,
        terms={k: columns(v) for k, v in terms.items()},
        log=log,
    )


def ident():
    return dict(
        schema="tfcd.invent.v1",
        protocol=digest(PAPER),
        contrast=digest(LAST),
        grammar=iv.stamp(),
        size=iv.SIZE,
        exercises=len(iv.questions()),
        physical_authority=False,
    )


def audit(report, previous, contrast):
    ensure(report["header"] == ident(), "different grammar")
    ensure(
        report["results"] == solve(previous, contrast, report["devices"]),
        "inconsistent program synthesis",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--compare", type=Path, default=ch.PREVIOUS)
    p.add_argument("--contrast", type=Path, default=LAST)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ensure(
        digest(args.compare) == digest(ch.PREVIOUS) and digest(args.contrast) == digest(LAST),
        "different source trials",
    )
    previous = json.loads(args.compare.read_bytes())
    contrast = json.loads(args.contrast.read_bytes())
    actual = ir.recorded(args.data, previous)
    solved = solve(previous, contrast, actual, True)
    for k, v in solved["totals"].items():
        print(
            k,
            *[
                v[i]
                for i in (
                    "extra",
                    "empty",
                    "single",
                    "multi",
                    "remaining",
                    "25_right",
                    "25_wrong",
                    "25_silent",
                    "32_right",
                    "32_wrong",
                    "32_silent",
                    "leg_right",
                    "leg_wrong",
                    "leg_silent",
                )
            ],
            flush=True,
        )
    result = dict(header=ident(), devices={k: v.encode() for k, v in actual.items()}, results=solved)
    audit(result, previous, contrast)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
