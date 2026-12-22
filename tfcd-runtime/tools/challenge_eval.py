"""Check if counterexamples expose faulty comparative concepts. Keep both failed controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import compare_eval as ce
import numpy as np

from tfcd.artifacts import digest
from tfcd.challenges import EXTRA, Challenge, Doubt, exercises, pool, signature
from tfcd.comparisons import Comparisons, Deck
from tfcd.trace import ensure

PROTOCOL = ce.ROOT / "research/CHALLENGE_PROTOCOL.md"
PREVIOUS = ce.ROOT / "research/evidence/compare.json"
CASES = {
    "honest": (0, 0, range(64)),
    "first": (1, 0, range(64)),
    "two": (2, 0, range(64)),
    "late": (0, 2, range(64)),
    "three": (2, 1, range(64)),
    "outside": (0, 0, range(64, 68)),
    "new": (0, 0, range(68, 76)),
}
POLICY = ("relax", "uniform", "challenge")
COLUMNS = tuple(
    ["questions", "problems", "identified", "unique_wrong", "empty", "uncertain"]
    + [f"{s}_{k}" for s in (*ce.SOURCES, "devices") for k in ("right", "wrong", "silent")]
)


def extra(x):
    seq = sorted(x)
    ensure(len(seq) == 25, "expected 25 readings")
    return (
        seq[18] - seq[6],
        x.index(seq[-1]),
        24 - x[::-1].index(seq[0]),
        abs(x[-1] - x[0]),
        sum(y > 0 for y in x),
        sum(abs(y) for y in x),
        x[0] + x[-1],
        sum((x[i + 1] - x[i]) ** 2 for i in range(24)),
    )


def more(pairs):
    return np.array(
        [
            [
                1 if a > b else 2 if a < b else 0
                for a, b in zip(extra(x.left), extra(x.right), strict=True)
            ]
            for x in pairs
        ],
        dtype=np.uint8,
    )


def report(pairs):
    return np.column_stack((ce.votes(pairs), more(pairs)))


def additions(previous, sets):
    data, _ = ce.labels(previous["inputs"])
    samples = {}
    for key in ce.PLANTS:
        q = sets[key]
        ensure(np.array_equal(ce.votes(q), data[key]), "wrong physical recordings")
        samples[key] = more(q).tolist()
    return samples


def original(p, code, first, deck, ref, prior):
    scenario = f"active-{first}" if code < 64 else "unrepresented"
    if code >= 68:
        asked, belief = ce.learn(deck, ref, p, code, scenario)
    else:
        prior_index = code if code < 64 else code - 64
        asked, exact, possible = prior["log"][p - 1][scenario]["transcripts"][prior_index]
        belief = ce.Belief(int(exact, 16), int(possible, 16))
    t = ce.replay(deck, ref, code, scenario, asked)
    ensure(t.model == belief, "different earlier meaning")
    errors = np.zeros(64, dtype=np.int16)
    for j, k in enumerate(asked):
        y = ref[k, code]
        answer = ce.respond(int(y)) if j < first else y
        errors += ref[k, :64] != answer
    state = Doubt.read(t)
    ensure(state.twice == ce.codes_within(errors, 2), "wrong starting tolerance")
    return t, errors, state


def ask(p, code, late, policy, topic, base, initial, probes):
    state = initial
    wrong = base.copy()
    seq = []
    rng = np.random.default_rng([876221, p, code, late])
    labels = []
    if policy != "relax":
        for turn in range(EXTRA):
            if not state.n:
                break
            if policy == "uniform":
                options = state.available(tuple(seq))
                j = options[int(rng.integers(len(options)))]
            else:
                j = Challenge(state, tuple(seq), tuple(labels), contrast=policy == "contrast").question
            ensure(j not in seq and j is not None, "invalid extra question")
            seq.append(j)
            y = int(probes[j, code])
            response = ce.respond(y) if turn < late else y
            state = state.vote(exercises(policy == "contrast")[j].votes[response])
            labels.append(response)
            wrong += probes[j, :64] != response
            ensure(
                [ce.codes_within(wrong, n) for n in (0, 1, 2)]
                == [state.perfect, state.once, state.twice],
                "challenged state no longer agrees",
            )
    if policy in ("challenge", "contrast") and labels:
        book = Comparisons({"詞": topic}, {"詞": tuple(labels)}, contrast=policy == "contrast")
        verification = book.verified["詞"]
        ensure(
            verification.complete and verification.state == state and tuple(seq) == verification.chosen,
            "changed reviewing questions",
        )
    else:
        book = None
    return state, seq, book


def accumulate(data, used, state, code, book, actual):
    out = Counter(
        dict(
            problems=1,
            questions=len(used),
            identified=int(state.twice == 1 << code),
            unique_wrong=int(state.n == 1 and state.twice != 1 << code),
            empty=int(state.n == 0),
            uncertain=int(state.n > 1),
        )
    )
    for source, item in data.items():
        expected = ce.answers(item, state.certificate())
        if actual and book is not None:
            ce.transfer(book, ["詞"], actual[source], expected)
        good = ce.counts(item[:, code], expected)
        for k, n in zip(("right", "wrong", "silent"), good, strict=True):
            out[source + "_" + k] = n
            if source != "leg":
                out["devices_" + k] += n
    return out


def solve(
    prior, supplement, actual=None, *, cases=CASES, strategies=POLICY, reference_table=report, width=8
):
    raw = prior["inputs"]
    data, _ = ce.labels(raw)
    for k in ce.PLANTS:
        extra_values = np.asarray(supplement[k])
        ensure(
            extra_values.shape == (20, width) and np.isin(extra_values, [0, 1, 2]).all(),
            "different new label range",
        )
        data[k] = np.column_stack((data[k], extra_values.astype(np.uint8)))
    probes = reference_table(exercises("contrast" in strategies))
    totals = {}
    by_person = {}
    by_word = {}
    logs = []
    for p in range(1, 9):
        deck = Deck(ce.make_body(raw["train"][p - 1]))
        reference = reference_table([q.pair for q in deck.picks])
        limbs = ce.tests(p, raw["legs"])
        data["leg"] = reference_table(limbs)
        if actual:
            actual["leg"] = limbs
        records = {}
        personal = {}
        original_topics = {}
        for condition, (first, late, targets) in cases.items():
            entries = []
            for code in targets:
                if (code, first) not in original_topics:
                    original_topics[code, first] = original(p, code, first, deck, reference, prior)
                topic, initial_errors, initial = original_topics[code, first]
                line = [len(topic.history)]
                for policy in strategies:
                    result, used, book = ask(
                        p, code, late, policy, topic, initial_errors, initial, probes
                    )
                    metrics = accumulate(data, used, result, code, book, actual)
                    if code < 64 and first + late <= 2:
                        ensure(
                            result.twice & (1 << code)
                            and not metrics["devices_wrong"]
                            and not metrics["leg_wrong"],
                            "incorrect under protected conditions",
                        )
                    key = condition + "-" + policy
                    totals.setdefault(key, Counter()).update(metrics)
                    personal.setdefault(key, Counter()).update(metrics)
                    by_word.setdefault(key, {}).setdefault(str(code), Counter()).update(metrics)
                    line.extend([used, f"{result.twice:016x}"])
                entries.append(line)
            records[condition] = entries
        logs.append(records)
        by_person[str(p)] = {k: [v[f] for f in COLUMNS] for k, v in personal.items()}
        if actual:
            print("complete", p, flush=True)
    return dict(
        columns=list(COLUMNS),
        totals={k: dict(v) for k, v in totals.items()},
        log=logs,
        people=by_person,
        words={k: {s: [v[f] for f in COLUMNS] for s, v in g.items()} for k, g in by_word.items()},
    )


def ident():
    return dict(
        schema="tfcd.challenge.v1",
        protocol=digest(PROTOCOL),
        prior=digest(PREVIOUS),
        pool=signature(),
        count=len(pool()),
        physical_authority=False,
    )


def audit(doc, previous):
    ensure(doc["header"] == ident(), "changed comparison audit")
    ensure(solve(previous, doc["additional"]) == doc["results"], "different challenge results")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--prior", type=Path, default=PREVIOUS)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ensure(digest(args.prior) == digest(PREVIOUS), "different comparison exercise")
    previous = json.loads(args.prior.read_bytes())
    dsads = args.data / "dsads-uci.zip"
    ensure(digest(dsads) == ce.SHA, "different people")
    material = dict(ce.inputs(dsads, args.data))
    ensure(json.loads(json.dumps(material.pop("data"))) == previous["inputs"], "different streams")
    supplement = additions(previous, material)
    result = solve(previous, supplement, material)
    for key, total in result["totals"].items():
        print(
            key,
            *[
                total[k]
                for k in (
                    "questions",
                    "identified",
                    "unique_wrong",
                    "empty",
                    "uncertain",
                    "devices_right",
                    "devices_wrong",
                    "devices_silent",
                )
            ],
            flush=True,
        )
    doc = dict(header=ident(), additional=supplement, results=result)
    audit(doc, previous)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)
