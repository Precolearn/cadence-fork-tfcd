"""Test novel effect phrases spoken by a withheld participant, including impostor words."""

import argparse
import base64
import itertools
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import acoustic_eval as sounds
import interview_eval as questions
from phrases_eval import truth

from tfcd.artifacts import digest
from tfcd.journal import journal
from tfcd.lab import Lab
from tfcd.trace import ensure
from tfcd.voice import interpret
from tfcd.worlds import Plant


def specification(i, lessons):
    _, roles, specs = questions.language(i)
    teacher = questions.teacher(specs)
    vocab = tuple(roles) + tuple(specs)
    known = {row["question"] for row in lessons}
    unseen = []
    for a, u, b in itertools.product(roles, specs, roles):
        phrase = (a, u, b)
        if " ".join(phrase) in known:
            continue
        triple = tuple(vocab.index(t) for t in phrase)
        moves = teacher[u]([roles[a]], [roles[b]])
        unseen.append((triple, moves))
    ensure(len(unseen) == 48 - len(lessons), "duplicate lesson")
    return vocab, unseen


def variants(triple):
    yield triple
    for index, impostor in itertools.product(range(3), range(7, 10)):
        yield (*triple[:index], impostor, *triple[index + 1 :])


def buttons(result):
    ensure(result["physical_authority"] is False, "movement authority")
    if not result["path"]:
        ensure(not result["keys"] and not result.get("simulator_checked"), "unguarded response")
        return "-"
    ensure(
        result.get("simulator_checked") and len(result["keys"]) == len(result["path"]) - 1,
        "unverified route",
    )
    return "".join(map(str, result["keys"]))


def trial(data, z, i, folder):
    item = questions.experiment(i, "active", folder)
    words, unseen = specification(i, item["lessons"])

    def clip(person, k, j):
        return base64.b64encode(sounds.read_file(z, person, k, j)).decode("ascii")

    with journal(folder) as owner:
        lab = Lab(owner, 200 + i)
        for p, k in itertools.product(range(6), range(7)):
            if p != i:
                state = lab.apply(
                    dict(
                        action="sound",
                        op="teach",
                        label=words[k],
                        audio=clip(p, k, 5),
                        sha256=owner.current.digest,
                    )
                )
        ensure(state["memory"] == dict.fromkeys(words, 5), "lost demonstrations")
        snapshot = owner.current.digest
        templates = lab.mind.sounds.pack()
    with journal(folder) as owner:
        lab = Lab(owner, 200 + i)
        ensure(owner.current.digest == snapshot and lab.mind.sounds.pack() == templates, "reopen failed")
        lab.train("gear")
        position = lab.mind.position["gear"]
        initial = lab.mind.pack()
        guesses = lab.mind.sounds.classify(tuple(data[i, k, j] for k in range(10) for j in range(5)))
        heard = "".join(str(words.index(g.word)) if g.word else "." for g in guesses)
        text, spoken = [], []
        for triple, _ in unseen:
            phrase = " ".join(words[k] for k in triple)
            text.append(buttons(lab.reply("新語 " + phrase)))
            for j in range(5):
                for tokens in variants(triple):
                    answer = interpret(lab, [guesses[k * 5 + j] for k in tokens], "language")
                    ensure("trial" not in answer and lab.token is None, "retained ticket")
                    if not spoken:
                        live = lab.apply(
                            dict(
                                action="sound",
                                op="hear",
                                mode="language",
                                clips=[clip(i, k, j) for k in tokens],
                                sha256=owner.current.digest,
                            )
                        )
                        ensure(answer == live["answer"], "different audio endpoint")
                    spoken.append(buttons(answer))
        ensure(lab.mind.pack() == initial, "held-out feedback")
        return dict(
            person=i,
            questions=item["lessons"],
            teaching=snapshot,
            position=list(position),
            heard=heard,
            text=text,
            spoken=spoken,
        )


def decode(plant, start, keys):
    if keys == "-":
        return None
    ensure(isinstance(keys, str) and 2 <= len(keys) <= 4 and all(x in "0123" for x in keys), "bad keys")
    path = [start]
    for k in keys:
        path.append(plant.transition(path[-1], int(k)))
    return path


def count(rows, audio, dialogues):
    ensure([row["person"] for row in rows] == list(range(6)), "speaker order")
    previous = {r["index"]: r["lessons"] for r in dialogues["rows"] if r["policy"] == "active"}
    total = dict(text=[0, 0, 0], sound=[0, 0, 0], unknown=[0, 0, 0], words=[0, 0, 0], verbatim=0)
    for i, row in enumerate(rows):
        plant = Plant("gear", 200 + i)
        start = tuple(row["position"])
        ensure(
            row["questions"] == previous[i] and len(bytes.fromhex(row["teaching"])) == 32,
            "changed teaching",
        )
        _, unseen = specification(i, previous[i])
        strict = audio["rows"][i]["subset"]["strict"]
        observed = row["heard"]
        ensure(
            observed == "".join(strict[50 * k : 50 * k + 5] for k in range(10)),
            "inconsistent sound recognition",
        )
        ensure(len(row["spoken"]) == len(unseen) * 50, "missing trials")
        cursor = 0
        for (triple, moves), response in zip(unseen, row["text"], strict=True):
            target = truth("gear", start, moves)
            text = decode(plant, start, response)
            total["text"][2 if text is None else int(target != text)] += 1
            for j in range(5):
                for n, tokens in enumerate(variants(triple)):
                    heard = tuple(observed[k * 5 + j] for k in tokens)
                    outcome = decode(plant, start, row["spoken"][cursor])
                    cursor += 1
                    if "." in heard:
                        ensure(outcome is None, "missing word was accepted")
                    if n == 0:
                        exact = tuple(map(str, triple)) == heard
                        total["verbatim"] += int(exact)
                        if exact:
                            ensure(text == outcome, "intact transcript, changed path")
                        for k, v in zip(triple, heard, strict=True):
                            total["words"][2 if v == "." else int(str(k) != v)] += 1
                    total["unknown" if n else "sound"][
                        2 if outcome is None else int(bool(n) or target != outcome)
                    ] += 1
    return total


def audit(doc, audio, dialogues):
    ensure(
        doc["schema"] == "tfcd.spoken.v1"
        and doc["dataset"] == sounds.SHA
        and doc["physical_authority"] is False
        and doc["protocol"] == digest(sounds.PROTOCOL),
        "speech setup",
    )
    ensure(doc["totals"] == count(doc["rows"], audio, dialogues), "changed speech action results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--acoustic", required=True, type=Path)
    parser.add_argument("--interview", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audio, dialogues = (
        json.loads(p.read_text(encoding="utf-8")) for p in (args.acoustic, args.interview)
    )
    sounds.audit(audio)
    data, info = sounds.load(args.source)
    ensure(info == audio["samples"], "different recordings")
    rows = []
    with ZipFile(args.source) as z, tempfile.TemporaryDirectory() as tmp:
        for i in range(6):
            rows.append(trial(data, z, i, Path(tmp) / str(i)))
            print("completed", i + 1, flush=True)
    doc = dict(
        schema="tfcd.spoken.v1",
        physical_authority=False,
        dataset=sounds.SHA,
        protocol=digest(sounds.PROTOCOL),
        rows=rows,
        totals=count(rows, audio, dialogues),
    )
    audit(doc, audio, dialogues)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(doc["totals"])
