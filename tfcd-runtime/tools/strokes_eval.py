"""External pen traces. No preloaded templates or character recognizer."""

import argparse
import hashlib
import itertools
import json
import random
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.strokes import Center, StrokeBook, normalize
from tfcd.trace import ensure

SHA = "c5d81282e46571d813fdcab06d67ef96c848c736922deaba5189a9658b1e43f6"
TRIALS = [("medium", 1), ("medium", 2), ("medium", 3), ("fast", 1), ("slow", 1)]
PEOPLE = list(range(2, 12))
EFFECTS = {"右": (1, 0), "上": (0, 1), "左": (-1, 0), "下": (0, -1)}


def read(path):
    ensure(hashlib.sha256(path.read_bytes()).hexdigest() == SHA, "unexpected pen corpus")
    data = {k: {} for k in PEOPLE}
    with zipfile.ZipFile(path) as archive:
        for f in archive.namelist():
            if not f.endswith(".xml") or "(pilot)" in f:
                continue
            _, user, speed, name = f.split("/")
            person = int(user[1:])
            i = int(name[-6:-4])
            row = ET.fromstring(archive.read(f))
            points = [[int(p.attrib["X"]), int(p.attrib["Y"])] for p in row.findall("Point")]
            data[person].setdefault(name[:-6], {})[speed, i] = points
    names = sorted(data[2])
    ensure(
        len(names) == 16
        and all(sorted(x) == names and all(len(d) == 30 for d in x.values()) for x in data.values()),
        "corpus split",
    )
    return names, data


def demos(person, names, n):
    for word in names:
        for trial in TRIALS[:n]:
            yield word, person[word][trial]


def test_set(person, names, all_traces=False):
    for word in names:
        for k, row in person[word].items():
            if all_traces or k not in TRIALS:
                yield word, row


def train(rows, names, mean=False):
    book = StrokeBook()
    if mean:
        for word in names:
            bank = [normalize(line) for w, line in rows if w == word]
            book.entries[word] = [Center(len(bank), np.rint(np.mean(bank, axis=0)))]
    else:
        for word, line in rows:
            book.teach(word, line, set(names))
    return book


def score(book, rows):
    counts = Counter(n=0, nearest=0, answered=0, correct=0)
    for word, line in rows:
        pred = book.match(line)
        counts["n"] += 1
        counts["nearest"] += int(pred.nearest == word)
        counts["answered"] += int(pred.word is not None)
        counts["correct"] += int(pred.word == word)
    counts["slots"] = sum(map(len, book.entries.values()))
    return dict(counts)


def split_test(person, names):
    out = {}
    for first, old, new in (("first", names[:8], names[8:]), ("last", names[8:], names[:8])):
        book = train(demos(person, old, 5), old)
        before = book.pack()
        out[first + "8"] = score(book, test_set(person, old))
        out[first + "8_unknown"] = score(book, test_set(person, new))
        for word, line in demos(person, new, 5):
            book.teach(word, line, set(names))
        data = book.pack()
        ensure(all(data[w] == before[w] for w in old), "old sign changed")
        out[first + "8_after"] = score(book, test_set(person, old))
    return out


def goal(start, effects):
    path = [start]
    for direction in effects:
        x, y = path[-1]
        u, v = EFFECTS[direction]
        path.append(((x + u) % 5, (y + v) % 5))
    return path


def cross(person, who, names, folder):
    moves = list(itertools.product(EFFECTS, repeat=2))
    random.Random(7000 + who).shuffle(moves)
    letters = ["z" + chr(97 + i) for i in range(16)]
    tokens = dict(zip(names, letters, strict=True))
    lessons = dict(zip(names, moves, strict=True))
    keys = {}
    seed = 198 + who
    root = folder / str(who)
    initialize(root)
    writes = Counter()
    with journal(root) as j:
        lab = Lab(j, seed)
        for i, w in enumerate(names):
            if not i % 8:
                lab.train("track")
            reply = lab.reply("如果 " + " ".join(lessons[w]))
            ensure(reply["path"] == goal(lab.mind.position["track"], lessons[w]), "track lesson")
            keys[w] = reply["keys"]
            ensure(lab.walk(reply["trial"], tokens[w])["kind"] == "walk", "failed source")
            for _, line in demos(person, [w], 5):
                writes[lab.stroke(line, tokens[w], j.current.digest)["operation"]] += 1
        high = len(j.current.encode())
        committed = j.current.digest
    with journal(root) as j:
        lab = Lab(j, seed)
        ensure(not lab.mind.live and j.current.digest == committed, "reload")
        lab.train("gear")
        plant = lab.worlds["gear"]
        current = j.current
        c = Counter(n=0, answered=0, correct=0, reached=0, old=0, wrong_mapping=0)
        start = lab.mind.position["gear"]
        for w, line in test_set(person, names):
            target = goal(start, lessons[w])
            observed = lab.stroke(line, "", current.digest)
            ensure(not observed["physical_authority"] and "trial" not in observed, "unauthorized")
            c["n"] += 1
            guess = observed["word"]
            c["answered"] += int(guess is not None)
            c["correct"] += int(guess == tokens[w])
            path = [start]
            for key in observed["keys"]:
                path.append(plant.transition(path[-1], key))
            c["reached"] += int(path == target and observed["path"] == target)
            if guess:
                idx = letters.index(guess)
                old = [start]
                for key in keys[names[idx]]:
                    old.append(plant.transition(old[-1], key))
                c["old"] += int(old == target)
                wrong = lab.mind.imagine("gear", [letters[(idx + 1) % 16]])
                c["wrong_mapping"] += int(bool(wrong and wrong[1] == target))
        ensure(
            lab.mind.trial_budget == 16 and current == j.current and current.data == lab.mind.pack(),
            "read polluted lesson",
        )
        return dict(
            result=dict(c),
            seed=seed,
            shape_counts=dict(writes),
            store_bytes=high,
            source=committed,
            target=j.current.digest,
            start=start,
        )


def aggregate(rows):
    return {k: sum(d[k] for d in rows) for k in rows[0]}


def run(archive):
    source, people = read(archive)
    # Anonymous IDs keep lengthy file names and any semantic cue out of the model.
    names = ["z" + chr(97 + i) for i in range(len(source))]
    mapping = dict(zip(names, source, strict=True))
    people = {who: {w: table[name] for w, name in mapping.items()} for who, table in people.items()}
    per = {}
    with tempfile.TemporaryDirectory() as td:
        for who, person in people.items():
            part = {}
            for n in (1, 3, 5):
                b = train(demos(person, names, n), names)
                part["teach" + str(n)] = score(b, test_set(person, names))
            mean = train(list(demos(person, names, 5)), names, True)
            part["mean5"] = score(mean, test_set(person, names))
            part.update(split_test(person, names))
            group = train(
                (sample for other in PEOPLE if other != who for sample in demos(people[other], names, 1)),
                names,
            )
            part["other9"] = score(group, test_set(person, names, True))
            route = cross(person, who, names, Path(td))
            ensure(
                all(route["result"][k] == part["teach5"][k] for k in ("n", "correct", "answered")),
                "grounded reader disagreement",
            )
            part["path"] = route["result"]
            print(who, part["teach5"], route["result"], flush=True)
            per[str(who)] = dict(scores=part, transfer=route)
    totals = {k: aggregate([v["scores"][k] for v in per.values()]) for k in per["2"]["scores"]}
    return dict(
        schema="tfcd.strokes.v1",
        protocol="research/STROKE_PROTOCOL.md",
        archive=SHA,
        names=mapping,
        people=per,
        totals=totals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = run(args.archive)
    with args.output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(report["totals"])
