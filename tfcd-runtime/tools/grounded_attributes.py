"""Post hoc gSCAN check using named attributes and a separate label-free directory."""

import argparse
import io
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import grounded_source

from tfcd.artifacts import digest, write
from tfcd.lesson_store import pack, restore
from tfcd.scene_rules import LessonBook
from tfcd.tiles import UNKNOWN, Sight, Tile
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
VERSION = "tfcd.attribute.replay.v1"
NAMES = ("circle", "square", "cylinder")
COLOURS = ("green", "red", "yellow", "blue")
OPS = {"turn left": 0, "turn right": 1, "stay": 2, "walk": 3, "push": 4, "pull": 5}
CASES = ("normal", "reverse", "lag")


def records(f):
    """Decode one JSON value at a time even when a block splits a string."""
    dec = json.JSONDecoder()
    buf = ""
    i = 0
    ended = False

    def more():
        nonlocal buf, i, ended
        ensure(not ended and len(buf) - i < 1048576, "broken source or oversized record")
        block = f.read(131072)
        ended = not block
        buf = buf[i:] + block
        i = 0

    def peek():
        nonlocal i
        while True:
            while i < len(buf) and buf[i].isspace():
                i += 1
            if i < len(buf):
                return buf[i]
            more()

    def take(c):
        nonlocal i
        ensure(peek() == c, "invalid separator")
        i += 1

    def value():
        nonlocal i
        peek()
        while True:
            try:
                result, i = dec.raw_decode(buf, i)
                return result
            except json.JSONDecodeError:
                more()

    take("{")
    while True:
        key = value()
        take(":")
        if key == "examples":
            break
        value()
        take(",")
    take("{")
    seen = set()
    while True:
        name = value()
        ensure(re.fullmatch("[a-z0-9_]+", name) and name not in seen, "invalid subset")
        seen.add(name)
        take(":")
        take("[")
        if peek() != "]":
            while True:
                yield name, value()
                if peek() == "]":
                    break
                take(",")
        take("]")
        if peek() == "}":
            break
        take(",")
    take("}")


def each(root, corpus):
    with (
        ZipFile(root / (corpus + ".zip")) as z,
        z.open(corpus + "/dataset.txt") as stream,
        io.TextIOWrapper(stream, encoding="utf8") as f,
    ):
        yield from records(f)


def cell(pos, side):
    y, x = (int(pos[k]) for k in ("row", "column"))
    ensure(0 <= x < side and 0 <= y < side, "off board")
    return y * side + x


def moves(r):
    return [OPS[w] for w in r["target_commands"].split(",")]


def expose(r, lexicon, training):
    s = r["situation"]
    n = int(s["grid_size"])
    visible = []
    for entry in s["placed_objects"].values():
        obj = entry["object"]
        visible.append(
            [
                cell(entry["position"], n),
                int(obj["size"]),
                NAMES.index(obj["shape"]),
                COLOURS.index(obj["color"]),
            ]
        )
    ids = []
    for token in r["command"].split(","):
        if training and token not in lexicon:
            ensure(len(lexicon) < UNKNOWN, "too many words")
            lexicon[token] = (137 + 71 * len(lexicon)) % UNKNOWN
        ids.append(lexicon.get(token, UNKNOWN))
    row = [n, cell(s["agent_position"], n), int(s["agent_direction"]), ids, sorted(visible, reverse=True)]
    if training:
        row.append(moves(r))
    return row


def export(raw, out):
    grounded_source.archives(raw)
    out.mkdir(mode=0o700)
    for corpus in grounded_source.SOURCE:
        dest = out / corpus
        dest.mkdir(mode=0o700)
        lexicon = {}
        with ExitStack() as stack:
            files = {}
            for group, r in each(raw, corpus):
                if group not in files:
                    files[group] = stack.enter_context(
                        (dest / (group + ".jsonl")).open("x", encoding="ascii", newline="\n")
                    )
                    print(corpus, "input", group, flush=True)
                data = expose(r, lexicon, group == "train")
                files[group].write(json.dumps(data, separators=(",", ":")) + "\n")


def read_view(parts):
    side, origin, facing, words, items = parts
    return Sight(tuple(words), origin, facing, tuple(Tile(*entry) for entry in items), side)


def predict(inputs, dest):
    """Runs in a fresh process. Reads only training plus numeric observations."""
    dest.mkdir(mode=0o700)
    for corpus in grounded_source.SOURCE:
        home = inputs / corpus
        store = dest / corpus
        store.mkdir(mode=0o700)
        book = LessonBook()
        with (home / "train.jsonl").open("rb") as f:
            for line in f:
                row = json.loads(line)
                steps = bytes(row.pop())
                book.learn(read_view(row), steps)
        blob = pack(book)
        with (store / "state.bin").open("xb") as f:
            f.write(blob)
        guide = restore(blob).compile()
        for data in sorted(home.glob("*.jsonl")):
            if data.stem == "train":
                continue
            print(corpus, "predict", data.stem, flush=True)
            with data.open("rb") as f, (store / data.name).open("xb") as out:
                previous = None
                for line in f:
                    view = read_view(json.loads(line))
                    normal = guide.predict(view)
                    reverse = guide.predict(view._replace(words=view.words[::-1]))
                    lag = guide.predict(view._replace(words=previous)) if previous is not None else None
                    row = [
                        None if m is None else (m.cell, list(m.actions or ()))
                        for m in (normal, reverse, lag)
                    ]
                    out.write(json.dumps(row, separators=(",", ":")).encode("ascii") + b"\n")
                    previous = view.words


def sources():
    return {
        p: digest(ROOT / p)
        for p in (
            "tools/grounded_attributes.py",
            "src/tfcd/scene_rules.py",
            "src/tfcd/lesson_store.py",
            "src/tfcd/tiles.py",
            "src/tfcd/action_trace.py",
            "src/tfcd/motor_phrases.py",
        )
    }


def stats():
    return {
        **dict(n=0, reordered=0, identical=0, lag_different=0),
        **{k: dict(total=0, cell=0, exact=0, declined=0) for k in CASES},
    }


def add(row, result, truth, previous):
    n = truth["situation"]
    target = cell(n["target_object"]["position"], int(n["grid_size"]))
    expected = moves(truth)
    sequence = truth["command"].split(",")
    row["n"] += 1
    row["reordered"] += int(sequence[::-1] != sequence)
    row["identical"] += int(result[0] == result[1])
    row["lag_different"] += int(previous is not None and previous != truth["command"])
    for k, response in zip(CASES, result, strict=True):
        if k == "lag" and previous is None:
            ensure(response is None, "lag must start with a missing command")
            continue
        where, actions = response
        counts = row[k]
        counts["total"] += 1
        counts["cell"] += int(where == target)
        counts["exact"] += int(actions == expected)
        counts["declined"] += int(not actions)


def score(raw, inputs, dest):
    grounded_source.archives(raw)
    series = {}
    for corpus in grounded_source.SOURCE:
        home = inputs / corpus
        store = dest / corpus
        groups = {}
        training = 0
        with ExitStack() as stack:
            saved = {}
            previous = {}
            for group, r in each(raw, corpus):
                if group == "train":
                    training += 1
                    continue
                if group not in groups:
                    print(corpus, "score", group, flush=True)
                    groups[group] = stats()
                    saved[group] = stack.enter_context((store / (group + ".jsonl")).open("rb"))
                add(groups[group], json.loads(next(saved[group])), r, previous.get(group))
                previous[group] = r["command"]
            for f in saved.values():
                ensure(f.read(1) == b"", "extra predictions")
        series[corpus] = dict(
            training=training, groups=groups, inputs=hashes(home), outputs=hashes(store)
        )
    return dict(version=VERSION, files=sources(), series=series)


def hashes(folder):
    return {p.name: digest(p) for p in folder.iterdir()}


def audit(doc, baseline, store=None):
    ensure(
        doc["files"] == sources()
        and doc["version"] == VERSION
        and doc["series"].keys() == grounded_source.SOURCE.keys(),
        "different named-attribute replay",
    )
    for corpus, record in doc["series"].items():
        base = baseline["series"][corpus]
        ensure(
            base["training"]["learned"] == record["training"]
            and record["groups"].keys() == base["groups"].keys(),
            "changed data",
        )
        cases = {name + ".jsonl" for name in record["groups"]}
        ensure(
            record["inputs"].keys() == cases | {"train.jsonl"}
            and record["outputs"].keys() == cases | {"state.bin"},
            "incorrect input or output files",
        )
        if store:
            ensure(
                record["inputs"] == hashes(store / "input" / corpus)
                and record["outputs"] == hashes(store / "output" / corpus),
                "changed observations or answers",
            )
        for name, row in record["groups"].items():
            first = base["groups"][name]["methods"]["compose"]
            ensure(
                row["n"] == first["n"]
                and row["normal"]["exact"] == first["exact"]
                and row["normal"]["cell"] == first["right_cell"]
                and row["normal"]["declined"] == first["declined"],
                "named-attribute replay differs",
            )
            ensure(
                0 <= row["reordered"] <= row["n"]
                and row["identical"] == row["n"]
                and row["reverse"] == row["normal"]
                and 0 <= row["lag_different"] < row["n"],
                "unexpected order control",
            )
            for k in CASES:
                data = row[k]
                ensure(
                    data["total"] == row["n"] - int(k == "lag")
                    and 0 <= data["cell"] <= data["total"]
                    and 0 <= data["exact"] <= data["total"] - data["declined"]
                    and data["declined"] >= 0,
                    "invalid control counts",
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("export", "predict", "score"))
    p.add_argument("work", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--original", type=Path)
    args = p.parse_args()
    work = args.work
    if args.command == "predict":
        ensure(args.source is None and args.original is None, "prediction does not take answers")
        reads = []

        def record(name, args):
            if (
                name == "open"
                and isinstance(args[0], (str, bytes))
                and not str(args[0]).endswith((".py", ".pyc"))
            ):
                reads.append(Path(args[0]).resolve())

        sys.addaudithook(record)
        predict(work / "input", work / "output")
        allowed = {
            p.resolve()
            for c in grounded_source.SOURCE
            for d in ("input", "output")
            for p in (work / d / c).iterdir()
        }
        ensure(set(reads) == allowed, "prediction used unexpected paths")
        return
    ensure(args.source is not None, "need archives")
    if args.command == "export":
        work.mkdir(mode=0o700)
        export(args.source, work / "input")
        return
    ensure(
        args.original is not None and not (work / "report.json").exists(),
        "need primary report and an unused output",
    )
    result = score(args.source, work / "input", work / "output")
    audit(result, json.loads(args.original.read_bytes()), work)
    write(work / "report.json", result)


if __name__ == "__main__":
    main()
