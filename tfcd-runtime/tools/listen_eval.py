"""Predeclared disjoint calibration pool with negative labels and a request to repeat."""

import argparse
import base64
import itertools
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import acoustic_eval as audio
import interview_eval as interview
import numpy as np
import spoken_eval as spoken
from phrases_eval import truth

from tfcd.acoustic import OTHER
from tfcd.artifacts import digest
from tfcd.journal import journal
from tfcd.lab import Lab
from tfcd.listening import Practice, repeated
from tfcd.trace import ensure
from tfcd.voice import interpret
from tfcd.worlds import Plant

PROTOCOL = Path(__file__).resolve().parents[1] / "research/VOICE_PRACTICE_PROTOCOL.md"
POLICIES = ("baseline", "uniform", "active", "ignore")
HOLD = (*range(5), *range(25, 50))


def sequence(i):
    pool = list(itertools.product(range(9), range(5, 25)))
    np.random.default_rng(172020 + i).shuffle(pool)
    return tuple(pool)


def random_questions(i):
    return [int(j) for j in np.random.default_rng(172220 + i).permutation(180)[:20]]


def train(data, z, i, name, folder, prior):
    interview_row = interview.experiment(i, "active", folder)
    words, _ = spoken.specification(i, interview_row["lessons"])
    pool = sequence(i)
    with journal(folder) as owner:
        lab = Lab(owner, 200 + i)

        def show(p, k, j):
            encoded = base64.b64encode(audio.read_file(z, p, k, j)).decode("ascii")
            lab.apply(
                dict(
                    action="sound",
                    op="teach",
                    audio=encoded,
                    label=words[k] if k < 7 else OTHER,
                    sha256=owner.current.digest,
                )
            )

        for p, k in itertools.product(range(6), range(7)):
            if p != i:
                show(p, k, 5)
        if name == "active":
            practice = Practice(lab.mind.sounds, tuple(data[i, k, j] for k, j in pool))
        answers = []
        for t in range(0 if name == "baseline" else 20):
            if name == "active":
                n = practice.ask(lab.mind.sounds, tuple(answers))
            elif name == "uniform":
                n = random_questions(i)[t]
            else:
                n = prior[t]
            answers.append(n)
            k, j = pool[n]
            if not (k >= 7 and name == "ignore"):
                show(i, k, j)
        receipt = owner.current.digest
        saved = lab.mind.sounds.pack()
    with journal(folder) as owner:
        lab = Lab(owner, 200 + i)
        ensure(
            lab.mind.sounds.pack() == saved and receipt == owner.current.digest,
            "calibration changed on restart",
        )
        lab.train("gear")
        start = lab.mind.position["gear"]
        snapshot = lab.mind.pack()
        guesses = lab.mind.sounds.classify(tuple(data[i, k, j] for k in range(10) for j in HOLD))
        doubles = [repeated(a, b) for a, b in zip(guesses[::2], guesses[1::2], strict=True)]
        paths = {}

        def spell(w):
            return "." if w is None else "x" if w == OTHER else str(words.index(w))

        for decisions in (guesses, doubles):
            used = {spell(v.word): v for v in decisions}
            # The downstream interpreter sees the accepted words only. Memoize each transcript.
            for transcript in itertools.product(used, repeat=3):
                code = "".join(transcript)
                if code in paths:
                    continue
                answer = interpret(lab, [used[c] for c in code], "language")
                ensure("trial" not in answer and lab.token is None, "motion authority")
                paths[code] = spoken.buttons(answer)
        ensure(snapshot == lab.mind.pack(), "changed evidence after predictions")
        return dict(
            questions=answers,
            receipt=receipt,
            position=list(start),
            memory=len(saved),
            first="".join(spell(g.first) for g in guesses),
            single="".join(spell(g.word) for g in guesses),
            double="".join(spell(g.word) for g in doubles),
            paths=paths,
        )


def validate_row(row, i, name, prior, source):
    pool = sequence(i)
    asked = row["questions"]
    ensure(
        len(asked) == len(set(asked)) == (0 if name == "baseline" else 20)
        and all(type(v) is int and 0 <= v < 180 for v in asked),
        "label pool",
    )
    if name == "uniform":
        ensure(asked == random_questions(i), "changed random draw")
    if name == "ignore":
        ensure(asked == prior, "different ablation schedule")
    labels = [min(7, pool[j][0]) for j in asked]
    expected = sum(min(8, 5 + labels.count(k)) for k in range(7)) + (
        0 if name == "ignore" else min(8, labels.count(7))
    )
    ensure(row["memory"] == expected and len(bytes.fromhex(row["receipt"])) == 32, "lost speech memory")
    top, one, two = (row[k] for k in ("first", "single", "double"))
    ensure(
        len(top) == len(one) == 300 and set(top) <= set("0123456.x") and set(one) <= set("0123456."),
        "malformed recording decisions",
    )
    ensure(all(a == b or b == "." for a, b in zip(top, one, strict=True)), "unmatched winner")
    ensure(
        two
        == "".join(
            top[j] if top[j] == top[j + 1] and one[j : j + 2] != ".." else "." for j in range(0, 300, 2)
        ),
        "different repetition rule",
    )
    if name == "baseline":
        strict = source["rows"][i]["subset"]["strict"]
        ensure(one == "".join(strict[50 * k + j] for k in range(10) for j in HOLD), "changed prior")
    return top, one, two


def scores(row, i, name, prior, source, lessons):
    _, one, two = validate_row(row, i, name, prior, source)
    _, unseen = spoken.specification(i, lessons)
    plant = Plant("gear", 200 + i)
    start = tuple(row["position"])
    keys = {"".join(v) for v in itertools.product(set(one), repeat=3)}
    ensure(set(row["paths"]) == keys, "missing transcript")
    decoded = {k: spoken.decode(plant, start, v) for k, v in row["paths"].items()}
    ensure(all(v is None for k, v in decoded.items() if "." in k), "accepted incomplete speech")
    result = {}
    for label, decisions, n in (("single", one, 30), ("double", two, 15)):
        stats = {
            key: [0, 0, 0]
            for key in ("known", "negative", "novel", "words", "negative_words", "novel_words")
        }
        for k in range(10):
            which = "words" if k < 7 else "negative_words" if k < 9 else "novel_words"
            for v in decisions[k * n : (k + 1) * n]:
                stats[which][2 if v == "." else int(v != str(k))] += 1
        for triple, moves in unseen:
            path = truth("gear", start, moves)
            for h, tokens in enumerate(spoken.variants(triple)):
                key = "known" if h == 0 else "novel" if 9 in tokens else "negative"
                for j in range(n):
                    got = decoded["".join(decisions[k * n + j] for k in tokens)]
                    stats[key][2 if got is None else int(bool(h) or got != path)] += 1
        result[label] = stats
    return result


def count(rows, source, dialogues):
    lessons = {r["index"]: r["lessons"] for r in dialogues["rows"] if r["policy"] == "active"}
    ensure(len(rows) == 6 and all(set(r) == set(POLICIES) for r in rows), "incomplete calibration")
    totals = {}
    for i, group in enumerate(rows):
        for name, row in group.items():
            observed = scores(row, i, name, group["active"]["questions"], source, lessons[i])
            ensure(observed == row["scores"], "person totals")
            if name not in totals:
                totals[name] = {}
            for mode, stats in observed.items():
                aggregate = totals[name].setdefault(mode, {})
                for what, values in stats.items():
                    aggregate[what] = [
                        u + v for u, v in zip(aggregate.get(what, [0, 0, 0]), values, strict=True)
                    ]
    return totals


def audit(doc, source, dialogues):
    ensure(
        doc["schema"] == "tfcd.listen.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["dataset"] == audio.SHA
        and doc["physical_authority"] is False,
        "experiment changed",
    )
    ensure(count(doc["rows"], source, dialogues) == doc["totals"], "repeated speech totals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--acoustic", required=True, type=Path)
    parser.add_argument("--interview", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source, dialogues = (
        json.loads(p.read_text(encoding="utf-8")) for p in (args.acoustic, args.interview)
    )
    audio.audit(source)
    data, info = audio.load(args.source)
    ensure(info == source["samples"], "altered recordings")
    lessons = {r["index"]: r["lessons"] for r in dialogues["rows"] if r["policy"] == "active"}
    rows = []
    with ZipFile(args.source) as z, tempfile.TemporaryDirectory() as tmp:
        for i in range(6):
            group = {}
            prior = []
            for name in POLICIES:
                row = train(data, z, i, name, Path(tmp) / f"{i}-{name}", prior)
                if name == "active":
                    prior = row["questions"]
                row["scores"] = scores(row, i, name, prior, source, lessons[i])
                group[name] = row
            rows.append(group)
            print("completed", i + 1, flush=True)
    doc = dict(
        schema="tfcd.listen.v1",
        physical_authority=False,
        dataset=audio.SHA,
        protocol=digest(PROTOCOL),
        rows=rows,
        totals=count(rows, source, dialogues),
    )
    audit(doc, source, dialogues)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    for name, result in doc["totals"].items():
        for mode, values in result.items():
            print(name, mode, *[values[k] for k in ("known", "negative", "novel")])
