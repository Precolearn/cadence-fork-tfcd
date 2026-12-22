"""Chronological acquisition after cross-device transfer. Keep labels behind the evaluator."""

import argparse
import hashlib
import json
import lzma
import random
from collections import Counter
from pathlib import Path

import motion_source as source
import natural_source
import numpy as np

from tfcd.artifacts import digest, write
from tfcd.grove import CHUNK, Forest
from tfcd.motion_data import FILES, foundation
from tfcd.movement import WIDTH, checked
from tfcd.scout import Choice, Reader, Teacher, choose, coordinates, separation
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SHARED = tuple(sorted(set(source.SOURCE.values())))
EXTRA = (6, 7, 8, 10, 12)
NEVER = (5, 9, 11)
NAMES = source.NAMES
FIXED = (
    "absolute",
    "portable",
    "angle",
    "relative",
    "landmarks",
    "nearest",
    "no_torso",
    "no_arm",
    "no_leg",
)
LIVE = ("active", "uniform", "center", "cold_active", "cold_uniform", "target_active", "reset")
METRICS = (
    "known",
    "correct",
    "silent",
    "wrong",
    "shared",
    "shared_correct",
    "new",
    "new_correct",
    "transfer",
    "transfer_correct",
    "unlabelled",
    "unlabelled_called",
    "mixed",
    "mixed_called",
)


def files():
    names = ("motion_data", "grove", "movement", "landmarks", "scout")
    paths = [f"src/tfcd/{k}.py" for k in names] + [
        "tools/motion_source.py",
        "tools/natural_source.py",
        "tools/scout_eval.py",
        "research/SCOUT_PROTOCOL.md",
        *(f"src/tfcd/data/{k}" for k in FILES),
    ]
    return {k: digest(ROOT / k) for k in paths}


def dump(v):
    return json.dumps(
        v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def code(data):
    return hashlib.sha256(dump(data)).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def timeline(rows, people):
    ensure([r["info"]["person"] for r in rows] == list(people), "wrong timeline")
    result = []
    for r in rows:
        meta = r["info"]
        x = np.asarray(r["x"], dtype="<i4")
        y = np.asarray(r["y"], dtype="<i2")
        n = meta["seconds"]
        ensure(
            len(y) == len(x) == n
            and x.shape == (n, WIDTH)
            and 50 * n + meta["dropped"] == meta["rows"]
            and 0 <= meta["dropped"] < 50
            and np.all((y >= -1) & (y < len(NAMES)))
            and source.provenance(y) == meta["labels"]
            and hashlib.sha256(x.tobytes()).hexdigest() == meta["features"],
            "corrupt seconds",
        )
        result.append((meta, [checked(tuple(v)) for v in r["x"]], r["y"]))
    return result


def count(y, pred):
    c = Counter()
    confusion = Counter()
    for answer, k in zip(pred, y, strict=True):
        guess = 0 if answer is None else NAMES.index(answer)
        if k <= 0:
            key = "mixed" if k < 0 else "unlabelled"
            c[key] += 1
            c[key + "_called"] += int(bool(guess))
            continue
        c["known"] += 1
        c["correct" if guess == k else "wrong" if guess else "silent"] += 1
        word = "shared" if k in SHARED else "new"
        c[word] += 1
        confusion[(k, guess)] += 1
        c[word + "_correct"] += int(guess == k)
        if k in NEVER:
            c["transfer"] += 1
            c["transfer_correct"] += int(guess == k)
    return {k: c[k] for k in METRICS} | dict(
        confusion=[[k, j, n] for (k, j), n in sorted(confusion.items())]
    )


def aggregate(parts):
    q = Counter()
    for result in parts:
        q.update({(a, b): n for a, b, n in result["confusion"]})
    return {k: sum(r[k] for r in parts) for k in METRICS} | dict(
        confusion=[[k, j, n] for (k, j), n in sorted(q.items())]
    )


def nearest(pool, value):
    a = coordinates(value)
    pairs = [(separation(a, c), label) for label, c in pool]
    closest = min(pairs)[0]
    labels = {w for distance, w in pairs if distance == closest}
    return labels.pop() if len(labels) == 1 else None


def learned(data):
    donors = tuple((r["name"], tuple(r["code"])) for r in data["prior"])
    prompts = tuple((r["name"], tuple(r["code"])) for r in data["landmarks"])
    ensure(
        len(donors) == 112
        and len(prompts) == 12
        and [r["person"] for r in data["landmarks"]] == [k for k in source.FIT for _ in range(4)],
        "unexpected calibration",
    )
    from tfcd.landmarks import Anchors

    base = Anchors.learn(NAMES[1:5], donors)
    anchors = Anchors.learn(NAMES[1:5], prompts)
    prepared = Teacher(tuple((w, base.transform(x)) for w, x in donors), anchors)
    ensure(prepared == foundation(), "training bank disagreement")
    return prepared, dict(
        absolute=Forest.fit(donors),
        portable=Forest.fit(donors, portable=True),
        angle=Forest.fit(tuple((w, base.transform(x, scale=False)) for w, x in donors)),
        relative=Forest.fit(prepared.donors),
        landmarks=Forest.fit(prompts),
    )


def fixed(known, banks, dataset):
    transformed = [(k, coordinates(x)) for k, x in known.donors]
    for _, x, _ in dataset:
        values = {mode: [] for mode in FIXED}
        for row in x:
            v = known.values(row)
            for label, forest in banks.items():
                features = (
                    v
                    if label == "relative"
                    else known.landmarks.transform(row, scale=False)
                    if label == "angle"
                    else row
                )
                values[label].append(forest.vote(features).label)
            values["nearest"].append(nearest(transformed, v))
            for j, key in enumerate(("no_torso", "no_arm", "no_leg")):
                answer = banks["relative"].without(v, 1 << j)
                ensure(
                    answer is None or answer == values["relative"][-1], "partial disagrees with complete"
                )
                values[key].append(answer)
        yield values


def recall(reader, x):
    return [reader.forest.vote(v).label for v in x]


def vote_digest(reader):
    f = reader.forest
    return code([reader.lessons, f.words, [(tree.root, tree.nodes) for tree in f.trees]])


def interaction(reader, person, x, y, mode):
    history = []
    predictions = []
    previous = []
    prior = None
    gen = random.Random(8999 + person)
    all_votes = []
    batch = ()
    for i, v in enumerate(x):
        item = Choice(v, reader.forest.vote(v), i * 1_000_000_000 + 980_000_000)
        predictions.append(item.outcome.label)
        previous.append(prior)
        all_votes.append([item.outcome.certain, item.outcome.rival])
        batch += (item,)
        if len(batch) != CHUNK:
            continue
        if mode.endswith("uniform"):
            slot = gen.randrange(CHUNK)
        elif mode == "center":
            slot = 9
        else:
            slot = choose(batch, reader.lessons).slot
        candidate = batch[slot]
        selected = i + 1 - CHUNK + slot
        ensure(
            candidate.at_ns // 1_000_000_000 == selected and selected <= i and len(predictions) == i + 1,
            "prediction not yet delivered",
        )
        # The teacher can inspect exactly this timestamp, only after prediction.
        label = y[selected]
        if label > 0:
            prior = NAMES[label]
            reader = reader.learned(candidate, prior)
        history.append([i, selected, label, vote_digest(reader)])
        batch = ()
    return reader, dict(pred=predictions, recent=previous, queries=history, votes=all_votes)


def online(known, dataset, mode, records):
    teacher = (
        Teacher()
        if mode.startswith("cold")
        else Teacher((), known.landmarks)
        if mode == "target_active"
        else known
    )
    reader = Reader.build(teacher)
    parts = []
    endings = []
    encoded = []
    for meta, x, y in dataset:
        if mode == "reset":
            reader = Reader.build(teacher)
        person = meta["person"]
        v = [teacher.values(row) for row in x]
        encoded.append(v)
        initial = recall(reader, v)
        m = vote_digest(reader)
        reader, run = interaction(reader, person, v, y, mode)
        last = recall(reader, v)
        endings.append(last)
        records.append([mode, person, m, initial, run, last])
        parts.append(
            dict(
                person=person,
                before=count(y, initial),
                live=count(y, run["pred"]),
                previous=count(y, run["recent"]),
                after=count(y, last),
                questions=len(run["queries"]),
                taught=sum(k > 0 for _, _, k, _ in run["queries"]),
                revision=vote_digest(reader),
                examples=len(reader.lessons),
                nodes=sum(len(t.nodes) for t in reader.forest.trees),
            )
        )
    for result, (_, _, y), v, old in zip(parts, dataset, encoded, endings, strict=True):
        new = recall(reader, v)
        result["final"] = count(y, new)
        pairs = [(a == NAMES[k], b == NAMES[k]) for a, b, k in zip(old, new, y, strict=True) if k > 0]
        result["lost"] = pairs.count((True, False))
        result["gain"] = pairs.count((False, True))
        records.append([mode, result["person"], "final", new])
    return dict(
        people=parts,
        questions=sum(r["questions"] for r in parts),
        taught=sum(r["taught"] for r in parts),
        lost=sum(r["lost"] for r in parts),
        gain=sum(r["gain"] for r in parts),
        **{k: aggregate([r[k] for r in parts]) for k in ("before", "live", "previous", "after", "final")},
    )


def evaluate(data, *, development=False):
    subset = source.FIT if development else source.HOLD
    streams = timeline(data["streams"], subset)
    teacher, banks = learned(data)
    logs = []
    rows = []
    for (meta, _, y), pred in zip(streams, fixed(teacher, banks, streams), strict=True):
        logs.append(["frozen", meta["person"], pred])
        rows.append({mode: count(y, out) for mode, out in pred.items()})
    online_runs = {mode: online(teacher, streams, mode, logs) for mode in LIVE}
    result = dict(
        schema="tfcd.motion.study.v1",
        development=development,
        sources=files(),
        datasets=[source.SHA, natural_source.SHA],
        traces=code(logs),
        inputs=code(data),
        tags=[v[0] for v in streams],
        fixed_people=rows,
        fixed={label: aggregate([r[label] for r in rows]) for label in FIXED},
        online=online_runs,
    )
    return result, logs


def validate(c, n):
    ensure(all(type(c[key]) is int and c[key] >= 0 for key in METRICS), "invalid count")
    rows = c["confusion"]
    ensure(all(k in range(1, 13) and v in range(13) and a > 0 for k, v, a in rows), "confusion table")
    ensure(
        n == c["known"] + c["mixed"] + c["unlabelled"]
        and c["known"] == sum(a for _, _, a in rows)
        and c["correct"] == sum(a for k, v, a in rows if k == v)
        and c["silent"] == sum(a for k, v, a in rows if not v)
        and c["wrong"] + c["correct"] + c["silent"] == c["known"]
        and c["unlabelled_called"] <= c["unlabelled"]
        and c["mixed_called"] <= c["mixed"],
        "wrong frame counts",
    )
    for label, group in (("shared", SHARED), ("new", EXTRA), ("transfer", NEVER)):
        ensure(
            c[label] == sum(a for k, _, a in rows if k in group)
            and c[label + "_correct"] == sum(a for k, v, a in rows if k in group and k == v),
            "wrong class split",
        )


def audit(doc, archive=None, *, development=False, replay=True):
    persons = source.FIT if development else source.HOLD
    ensure(
        doc["schema"] == "tfcd.motion.study.v1"
        and doc["development"] is development
        and doc["sources"] == files()
        and doc["datasets"] == [source.SHA, natural_source.SHA],
        "unexpected source",
    )
    ensure(
        [m["person"] for m in doc["tags"]] == list(persons)
        and set(doc["fixed"]) == set(FIXED)
        and set(doc["online"]) == set(LIVE),
        "different groups",
    )
    durations = [r["seconds"] for r in doc["tags"]]
    for label in FIXED:
        for n, r in zip(durations, doc["fixed_people"], strict=True):
            validate(r[label], n)
        ensure(
            doc["fixed"][label] == aggregate([r[label] for r in doc["fixed_people"]]),
            "incorrect frozen result",
        )
    for test in doc["online"].values():
        parts = test["people"]
        for p, n, r in zip(persons, durations, parts, strict=True):
            ensure(
                r["person"] == p
                and 0 <= r["taught"] <= r["questions"] == n // CHUNK
                and r["examples"] <= 384
                and r["gain"] - r["lost"] == r["final"]["correct"] - r["after"]["correct"],
                "wrong retention",
            )
            for k in ("before", "live", "after", "previous", "final"):
                validate(r[k], n)
        for k in ("before", "live", "after", "previous", "final"):
            ensure(aggregate([r[k] for r in parts]) == test[k], "mismatched counts")
        for k in ("questions", "taught", "lost", "gain"):
            ensure(sum(r[k] for r in parts) == test[k], "different lesson results")
    ensure(doc["online"]["reset"]["before"] == doc["fixed"]["relative"], "reset kept knowledge")
    if archive is not None:
        ensure(read(archive / "report.json") == doc, "different motion report")
        with lzma.open(archive / "trials.xz", "rb") as f:
            body = f.readline()
            actual = f.readline()
            ensure(not f.read(1), "extra data")
        data = json.loads(body)
        ensure(
            code(data) == doc["inputs"] and code(json.loads(actual)) == doc["traces"],
            "changed motion evidence",
        )
        if replay:
            expected, events = evaluate(data, development=development)
            ensure(expected == doc and dump(events) + b"\n" == actual, "prediction mismatch")


def prepare(mhealth, pamap, development):
    donors = source.prior(pamap)
    dev = list(source.study(mhealth, source.FIT))
    for name, body in source.resources(donors, dev).items():
        if name == "motion.json":
            ensure(hashlib.sha256(body).hexdigest() == FILES[name], "unexpected development samples")
        else:
            import zlib

            from tfcd.motion_data import load

            ensure(zlib.decompress(body) == zlib.decompress(load(name)), "changed development input")
    _, _, prompts = source.origins(donors, dev)
    trials = dev if development else source.study(mhealth, source.HOLD)
    records = [dict(info=m, x=c.tolist(), y=y.tolist()) for m, _, c, y in trials]
    return dict(prior=donors, landmarks=prompts, streams=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mhealth", type=Path)
    p.add_argument("pamap", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = files()
    data = prepare(args.mhealth, args.pamap, args.development)
    print("Complete seconds", [record["info"]["seconds"] for record in data["streams"]], flush=True)
    report, history = evaluate(data, development=args.development)
    ensure(snapshot == files(), "source changed during exercise")
    with lzma.open(args.out / "trials.xz", "xb", preset=0) as archive:
        archive.write(dump(data) + b"\n" + dump(history) + b"\n")
    write(args.out / "report.json", report)
    audit(report, args.out, development=args.development, replay=False)
    for label, t in report["fixed"].items():
        print(label, t["shared_correct"], t["transfer_correct"], t["silent"])
    for label, t in report["online"].items():
        print(
            label,
            t["live"]["correct"],
            t["live"]["new_correct"],
            t["previous"]["correct"],
            t["questions"],
            t["taught"],
            t["lost"],
        )
