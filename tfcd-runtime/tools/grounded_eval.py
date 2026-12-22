"""Fit opaque-word motion programs; freeze predictions before opening answers."""

import argparse
import hashlib
import json
import lzma
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import grounded_source as source

from tfcd.artifacts import digest, write
from tfcd.lesson_store import pack, restore
from tfcd.scene_rules import Guide, LessonBook, Response
from tfcd.tiles import UNKNOWN, Sight, Tile
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.grounded.v1"
METHODS = ("compose", "fixed", "basic", "table")
REASONS = (
    "plan",
    "unknown",
    "ambiguous",
    "no_target",
    "intent",
    "route",
    "manner",
    "turn",
    "force",
    "length",
    "not_stored",
)
SOURCE_FILES = (
    "research/GROUNDED_PROTOCOL.md",
    "research/GROUNDED_RULES.md",
    "licenses/gSCAN.txt",
    "src/tfcd/tiles.py",
    "src/tfcd/action_trace.py",
    "src/tfcd/motor_phrases.py",
    "src/tfcd/scene_rules.py",
    "src/tfcd/lesson_store.py",
    "tools/grounded_source.py",
    "tools/grounded_eval.py",
)


def files():
    return {p: digest(ROOT / p) for p in SOURCE_FILES}


def token(x):
    return 254 - x if x != UNKNOWN else x


def recode(s):
    return Sight(
        tuple(map(token, s.words)),
        s.origin,
        s.facing,
        tuple(Tile(t.cell, t.rank, (2, 0, 1)[t.form], (2, 3, 1, 0)[t.hue]) for t in reversed(s.tiles)),
        s.side,
    )


def command_key(s, goal):
    y, x = divmod(goal, s.side)
    row, col = divmod(s.origin, s.side)
    return bytes([s.side, s.facing, y - row + 12, x - col + 12, *s.words])


def table_lookup(s, primary, memory):
    # A generous baseline. Allow the table to borrow the learner's selected cell
    # even when a corresponding motion program could not be constructed.
    if primary.cell is None:
        return primary
    stored = memory.get(command_key(s, primary.cell))
    if stored is None:
        return Response(primary.cell, None, "not_stored")
    return Response(primary.cell, stored, "plan")


def most_common(counts):
    best = max(counts.values())
    return min(v for v in counts if counts[v] == best)


def binary(path, data):
    with path.open("xb") as f:
        f.write(data)
    return {"bytes": len(data), "sha256": digest(path)}


def reverse_if(seq, alternate):
    return reversed(list(seq)) if alternate else seq


def raw_sights(folder, group):
    return source.frames(folder / (group + ".seen"))


def read_view(raw, alternate):
    s = source.unpack(raw)
    return recode(s) if alternate else s


def train(folder, out, alternate):
    book = LessonBook()
    freq = defaultdict(Counter)
    known = set()
    inputs = set()
    refused = Counter()
    longest = 0
    training = zip(raw_sights(folder, "train"), source.frames(folder / "train.demo"), strict=True)
    for raw, demo in reverse_if(training, alternate):
        sight = read_view(raw, alternate)
        inputs.add(raw)
        known.add(sight.words)
        longest = max(longest, len(demo))
        try:
            showing = book.learn(sight, demo)
        except ValueError as exc:
            refused[str(exc)] += 1
            continue
        freq[command_key(sight, showing.target.cell)][demo] += 1
    data = pack(book)
    snapshot = binary(out / "model.tlb", data)
    ensure(restore(data) == book, "incomplete model serialization")
    guide = restore((out / "model.tlb").read_bytes()).compile()
    memory = {k: most_common(v) for k, v in freq.items()}
    payload = b"".join(source.frame(key) + source.frame(value) for key, value in sorted(memory.items()))
    lookup = binary(out / "sentences.bin", payload)
    stats = dict(
        learned=book.lessons,
        rejected=dict(refused),
        sentences=len(known),
        visible=len(inputs),
        max_steps=longest,
        tokens=len(book.clues),
        frequency=sorted(v.seen for v in book.clues.values()),
        table_rows=len(memory),
        model=snapshot,
        table=lookup,
        axes=list(guide.defaults),
        force=list(guide.force),
        reversal=guide.reversal,
    )
    return guide, memory, known, inputs, stats


def response(value):
    return bytes(
        [UNKNOWN if value.cell is None else value.cell, REASONS.index(value.status)]
    ) + source.frame(value.actions or b"")


def answers(guide: Guide, memory, sight):
    base = guide.predict(sight)
    fixed = guide.predict(sight, fixed=True)
    basic = guide.predict(sight, basic=True)
    return (base, fixed, basic, table_lookup(sight, base, memory))


def predict(folder, out, group, learner, alternate):
    guide, memory, known, inputs, _stats = learner
    seq = []
    for raw in reverse_if(raw_sights(folder, group), alternate):
        sight = read_view(raw, alternate)
        result = answers(guide, memory, sight)
        tags = bytes([int(sight.words not in known), int(raw in inputs), int(UNKNOWN in sight.words)])
        seq.append(tags + b"".join(map(response, result)))
    if alternate:
        seq.reverse()
    raw = b"".join(seq)
    item = binary(out / (group + ".xz"), lzma.compress(raw, preset=1))
    return dict(**item, count=len(seq), data=hashlib.sha256(raw).hexdigest())


def empty():
    return dict(
        n=0,
        exact=0,
        right_cell=0,
        none_cell=0,
        wrong=0,
        declined=0,
        earlier=0,
        later=0,
        diverged=0,
        novel_exact=0,
        long_exact=0,
        reasons=Counter(),
    )


def score_one(rec, answer, novel, long, target, actions):
    rec["n"] += 1
    rec["right_cell"] += int(answer.cell == target)
    rec["none_cell"] += int(answer.cell is None)
    if answer.actions is None:
        rec["declined"] += 1
        rec["reasons"][answer.status] += 1
    elif answer.actions == actions:
        rec["exact"] += 1
        rec["novel_exact"] += novel
        rec["long_exact"] += long
    else:
        rec["wrong"] += 1
        key = (
            "earlier"
            if actions.startswith(answer.actions)
            else "later"
            if answer.actions.startswith(actions)
            else "diverged"
        )
        rec[key] += 1


def score(folder, out, group, item, training_max):
    """The first function in a run that opens a gold file."""
    raw = lzma.decompress((out / (group + ".xz")).read_bytes())
    ensure(hashlib.sha256(raw).hexdigest() == item["data"], "prediction changed")
    cursor = 0
    tally = {k: empty() for k in METHODS}
    counts = Counter({k: 0 for k in ("n", "novel", "duplicate", "unknown", "long", "steps", "max_steps")})
    for truth in source.frames(folder / (group + ".gold")):
        target, actions = truth[0], truth[1:]
        novel, duplicate, unknown = raw[cursor : cursor + 3]
        ensure(max(novel, duplicate, unknown) <= 1, "flags out of range")
        cursor += 3
        long = int(len(actions) > training_max)
        counts.update(
            n=1, novel=novel, duplicate=duplicate, unknown=unknown, long=long, steps=len(actions)
        )
        counts["max_steps"] = max(counts["max_steps"], len(actions))
        for which in METHODS:
            dest, reason = raw[cursor : cursor + 2]
            n = int.from_bytes(raw[cursor + 2 : cursor + 4], "little")
            trace = raw[cursor + 4 : cursor + 4 + n]
            cursor += 4 + n
            ensure(
                len(trace) == n and (reason == 0) == bool(trace) and reason < len(REASONS),
                "invalid response",
            )
            value = Response(None if dest == UNKNOWN else dest, trace or None, REASONS[reason])
            score_one(tally[which], value, novel, long, target, actions)
    ensure(cursor == len(raw) and counts["n"] == item["count"], "unmatched predictions")
    return dict(**counts, methods=tally, output=item)


def read(path):
    return json.loads(path.read_bytes())


def validate_cache(folder, index, answers_too):
    groups = index["groups"]
    ensure(
        index["schema"] == 1
        and index["source"] == source.SOURCE[folder.name][1]
        and {"train", "dev"} <= groups.keys()
        and all(re.fullmatch(r"[a-z0-9_]+", k) for k in groups),
        "incorrect data source",
    )
    ensure((set(groups) == {"train", "dev"}) == index["development"], "development group mismatch")
    tokens = index["tokens"]
    ensure(0 < len(tokens) < UNKNOWN and len(tokens) == len(set(tokens)), "invalid vocabulary")
    for name, entry in groups.items():
        ensure(entry["count"] > 0 and digest(folder / (name + ".seen")) == entry["seen"], "invalid input")
        if answers_too or name == "train":
            ext = ".demo" if name == "train" else ".gold"
            ensure(digest(folder / (name + ext)) == entry["labels"], "invalid labels")


def mark():
    return time.perf_counter_ns(), time.process_time_ns()


def used(start):
    wall, cpu = mark()
    return dict(wall=wall - start[0], cpu=cpu - start[1])


def run(cache, out, alternate, development):
    out.mkdir(mode=0o700)
    series = {}
    timings = {}
    # Finish both corpora before reading the first evaluation answer.
    for name in source.SOURCE:
        folder = cache / name
        dest = out / name
        dest.mkdir(mode=0o700)
        index = read(folder / "index.json")
        ensure(index["development"] is development, "different evaluation mode")
        validate_cache(folder, index, False)
        t = mark()
        learner = train(folder, dest, alternate)
        stats = learner[-1]
        timings[name] = {"train": used(t)}
        print(name, "train", stats["learned"], stats["rejected"], stats["model"]["bytes"], flush=True)
        outputs = {}
        for key in sorted(set(index["groups"]) - {"train"}):
            t = mark()
            outputs[key] = predict(folder, dest, key, learner, alternate)
            timings[name][key] = used(t)
            print(name, "closed", key, outputs[key]["count"], flush=True)
        series[name] = dict(
            source=index["source"], index=digest(folder / "index.json"), training=stats, groups=outputs
        )
        del learner
    for name, record in series.items():
        folder = cache / name
        validate_cache(folder, read(folder / "index.json"), True)
        for key, payload in record["groups"].items():
            row = score(folder, out / name, key, payload, record["training"]["max_steps"])
            record["groups"][key] = row
            print(
                name,
                key,
                row["n"],
                row["novel"],
                *[row["methods"][m]["exact"] for m in METHODS],
                flush=True,
            )
    doc = dict(
        schema=SCHEMA,
        files=files(),
        alternate=alternate,
        development=development,
        series=series,
        timing_ns=timings,
        python=list(sys.version_info[:3]),
    )
    audit(doc, alternate, cache, out)
    write(out / "report.json", doc)
    return doc


def audit(doc, alternate, cache=None, out=None):
    ensure(
        doc["schema"] == SCHEMA and doc["files"] == files() and doc["alternate"] is alternate,
        "different learner",
    )
    ensure(set(doc["series"]) == source.SOURCE.keys(), "missing corpus")
    for name, record in doc["series"].items():
        stats = record["training"]
        groups = record["groups"]
        ensure(
            record["source"] == source.SOURCE[name][1]
            and "dev" in groups
            and (len(groups) == 1) == doc["development"]
            and "train" not in groups,
            "different partition",
        )
        n = stats["learned"] + sum(stats["rejected"].values())
        ensure(
            0 < stats["tokens"] == len(stats["frequency"]) < 255
            and n >= max(stats["visible"], stats["sentences"])
            and stats["learned"] > 0
            and stats["model"]["bytes"] > 0,
            "invalid training data",
        )
        if cache:
            index = read(cache / name / "index.json")
            validate_cache(cache / name, index, True)
            ensure(
                record["index"] == digest(cache / name / "index.json")
                and n == index["groups"]["train"]["count"]
                and set(groups) == (index["groups"].keys() - {"train"}),
                "wrong split",
            )
        if out:
            model = out / name / "model.tlb"
            table = out / name / "sentences.bin"
            ensure(
                stats["model"] == dict(bytes=model.stat().st_size, sha256=digest(model))
                and restore(model.read_bytes()).lessons == stats["learned"]
                and stats["table"] == dict(bytes=table.stat().st_size, sha256=digest(table)),
                "altered model",
            )
        for key, row in groups.items():
            total = row["n"]
            ensure(
                0 < total == row["output"]["count"]
                and 0 <= row["novel"] + row["duplicate"] <= total
                and 0 <= row["long"] <= total
                and 0 <= row["unknown"] <= row["novel"]
                and row["steps"] >= total
                and row["methods"].keys() == set(METHODS),
                "wrong row count",
            )
            for result in row["methods"].values():
                ensure(
                    total == result["n"] == result["exact"] + result["wrong"] + result["declined"]
                    and result["wrong"] == result["earlier"] + result["later"] + result["diverged"]
                    and result["declined"] == sum(result["reasons"].values())
                    and 0 <= result["novel_exact"] <= min(row["novel"], result["exact"])
                    and 0 <= result["long_exact"] <= min(row["long"], result["exact"])
                    and result["right_cell"] + result["none_cell"] <= total
                    and result["none_cell"] <= result["declined"],
                    "inconsistent action counts",
                )
            ensure(row["methods"]["table"]["novel_exact"] == 0, "lookup solved an unseen instruction")
            if cache:
                ensure(total == index["groups"][key]["count"], "dropped cases")
            if out and cache:
                path = out / name / (key + ".xz")
                ensure(
                    digest(path) == row["output"]["sha256"]
                    and path.stat().st_size == row["output"]["bytes"]
                    and score(cache / name, out / name, key, row["output"], stats["max_steps"]) == row,
                    "prediction audit failed",
                )
        timings = doc["timing_ns"][name]
        ensure(
            timings.keys() == (set(groups) | {"train"})
            and all(t.get("cpu", 0) > 0 and t.get("wall", 0) > 0 for t in timings.values()),
            "missing timing",
        )


def agree(first, second):
    ensure(
        not first["alternate"] and second["alternate"] and first["development"] == second["development"],
        "wrong pair",
    )
    for key in source.SOURCE:
        a, b = (report["series"][key] for report in (first, second))
        ensure(
            a["index"] == b["index"] and a["groups"] == b["groups"],
            "predictions changed under permutation",
        )
        x, y = (dict(v["training"]) for v in (a, b))
        for k in ("table", "model"):
            ensure(x.pop(k)["bytes"] == y.pop(k)["bytes"], "different storage")
        ensure(x == y, "different measured population")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--recode", type=Path, help="path to the original report.json, also reverse input order"
    )
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    result = run(args.cache, args.out, bool(args.recode), args.development)
    if args.recode:
        agree(read(args.recode), result)
        print("exactly equal on every recorded prediction")
